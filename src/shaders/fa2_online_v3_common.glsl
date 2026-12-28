#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
// Single-pass online-softmax FlashAttention-2 prefill kernel V3 (opt-in IRIS_FA2_ONLINE_V3=1).
// WMMA F16, wave32 required subgroup, WG=256 = 8 waves = 2 query groups (qm in {0,1})
// x 4 split-D waves (wd in 0..3).
// Tile: M=16 = 4 GQA heads x 4 query tokens per query group; the 2 query groups are
// 2 consecutive 4-token tiles (2*wg_q + qm) of the SAME KV head => Br = 32 query rows / WG.
// ALL 256 threads cooperatively load each Bc=16 K and V tile into skv4 ONCE and both
// query groups consume it, cutting KV global memory reads by 2x (2x KV DRAM reuse).
// Each qm keeps its own qreg[KSTEPS] (loaded at prologue through skv4), its own
// oacc[NT] + running (m_i, l_i) row stats, and disjoint sred/sp4 slices. Per-block
// arithmetic/order per query group is identical to V2 (extra KV blocks outside a
// group's causal/sliding range are all-masked exact no-ops), so V3 is bit-identical
// (bitdiff = 0) to IRIS_FA2_ONLINE_V2=1.
// LDS d512 = 16*130*8 (skv4 16,640) + 8*256*4 (sred 8,192) + 2*96*8 (sp4 1,536)
//          + 4*32*4 (scalars 512) = 26,880 B (2 WGs x 8 waves = 16 waves/WGP)
// LDS d256 = 16*66*8 (8,448) + 8,192 + 1,536 + 512 = 18,688 B (3 WGs x 8 = 24 waves/WGP)
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer Qb { vec4 q4[]; };      // [T, 8, D] f32
layout(std430, binding = 1) readonly buffer Kb { f16vec4 k4[]; };   // KV cache K f16
layout(std430, binding = 2) readonly buffer Vb { f16vec4 v4[]; };   // KV cache V f16
layout(std430, binding = 3) writeonly buffer Ob { float o[]; };     // [T, 8, D] f32

layout(push_constant) uniform PC {
    uint T;
    uint seq_kv;
    uint pos0;
    uint sliding;
    uint ntiles;   // ceil(T / 4): 4-token query tiles (V3 groups them in pairs)
    float scale;
    uint kv_row_off;
} pc;

const uint DIM = FA2_D;
const uint PADF = DIM + 8u;     // padded f16 row stride (520 or 264)
const uint PADV = PADF / 4u;    // f16vec4 row stride (130 or 66)
const uint QCH = DIM / 4u;      // f16vec4/vec4 chunks per full row
const uint DSUB = DIM / 4u;     // f16 columns per wave slice
const uint DSV = DSUB / 4u;     // f16vec4 columns per wave slice
const uint NT = DSUB / 16u;     // PV N tiles (8 for D=512, 4 for D=256)
const uint KSTEPS = DSUB / 16u; // QK K16 steps per wave (8 or 4)
const uint WS = 256u;           // per-wave sred slice stride (floats): one 16x16 tile

shared f16vec4 skv4[16u * PADV];  // Q staging (sequential qm=0/qm=1), then shared K/V tile
shared float sred[2u * 4u * WS];  // per (qm, wd) QK partials; masked scores in wd=0; O store
shared f16vec4 sp4[2u * 16u * 6u];// P 16x16 f16 per qm, padded stride 6 f16vec4
shared float srowmax[32u];
shared float srowsum[32u];
shared float srowalpha[32u];
shared float smax[32u];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint wave = tid >> 5u;
    uint lane = tid & 31u;
    uint qm = wave >> 2u;          // query group 0 or 1
    uint wd = wave & 3u;           // split-D wave 0..3
    uint wbase = wave * WS;
    uint x = gl_WorkGroupID.x;
    uint ngroups = (pc.ntiles + 1u) >> 1u; // 2 query tiles per group
    uint kh = x / ngroups;
    uint qg = x % ngroups;
    uint t0 = (2u * qg + qm) * 4u; // this wave's query tile base token

    if (tid < 32u) {
        srowmax[tid] = -1e30f;
        srowsum[tid] = 0.0f;
        srowalpha[tid] = 1.0f;
    }

    // ---- stage Q for query group 0 then 1 through skv4; each qm preloads its own
    //      cooperative-matrix A register fragments qreg[KSTEPS] ----
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qreg[KSTEPS];
    for (uint qmg = 0u; qmg < 2u; ++qmg) {
        uint tbase = (2u * qg + qmg) * 4u;
        for (uint idx = tid; idx < 16u * QCH; idx += 256u) {
            uint m = idx / QCH;
            uint c = idx % QCH;
            uint tt = m & 3u;
            uint hh = m >> 2u;
            uint t = tbase + tt;
            vec4 v = vec4(0.0);
            if (t < pc.T) {
                uint h = kh * 4u + hh;
                v = q4[(t * 8u + h) * QCH + c];
            }
            skv4[m * PADV + c] = f16vec4(float16_t(v.x), float16_t(v.y),
                                         float16_t(v.z), float16_t(v.w));
        }
        barrier();
        if (qm == qmg) {
            [[unroll]] for (int ks = 0; ks < int(KSTEPS); ++ks) {
                uint off = wd * DSV + uint(ks) * 4u;
                coopMatLoad(qreg[ks], skv4, off, PADV, gl_CooperativeMatrixLayoutRowMajor);
            }
        }
        barrier();
    }

    // ---- shared KV block range: union of both query groups' causal/sliding ranges
    //      (16-aligned step; extra blocks for one group are all-masked exact no-ops) ----
    uint t0a = (2u * qg) * 4u;
    uint t0b = t0a + 4u;
    uint tmaxa = min(t0a + 3u, pc.T - 1u);
    uint tmaxb = min(t0b + 3u, pc.T - 1u);
    uint qfirsta = pc.pos0 + t0a;
    uint qfirstb = pc.pos0 + t0b;
    uint qlasta = pc.pos0 + tmaxa;
    uint qlastb = pc.pos0 + tmaxb;
    uint kvstarta = 0u;
    uint kvstartb = 0u;
    if (pc.sliding != 0u && qfirsta + 1u > pc.sliding) kvstarta = qfirsta + 1u - pc.sliding;
    if (pc.sliding != 0u && qfirstb + 1u > pc.sliding) kvstartb = qfirstb + 1u - pc.sliding;
    uint kb0 = min(kvstarta & ~15u, kvstartb & ~15u);
    uint kv_end = max(min(qlasta + 1u, pc.seq_kv), min(qlastb + 1u, pc.seq_kv));

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> oacc[NT];
    [[unroll]] for (uint nt = 0; nt < NT; ++nt)
        oacc[nt] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    // ================= SINGLE PASS: online softmax =================
    for (uint kvb = kb0; kvb < kv_end; kvb += 16u) {
        // ---- load K block cooperatively with all 256 threads (shared by both qm) ----
        for (uint idx = tid; idx < 16u * QCH; idx += 256u) {
            uint r = idx / QCH;
            uint c = idx % QCH;
            uint kvpos = kvb + r;
            f16vec4 v = f16vec4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kvpos < pc.seq_kv) v = k4[((pc.kv_row_off + kvpos) * 2u + kh) * QCH + c];
            skv4[r * PADV + c] = v;
        }
        barrier();

        // ---- QK WMMA partials: each (qm, wd) wave multiplies its own qreg by the
        //      shared K tile; partials land in the wave's sred slice ----
        {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> kf;
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> sacc;
            sacc = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
            [[unroll]] for (int ks = 0; ks < int(KSTEPS); ++ks) {
                uint off = wd * DSV + uint(ks) * 4u;
                coopMatLoad(kf, skv4, off, PADV, gl_CooperativeMatrixLayoutColumnMajor);
                sacc = coopMatMulAdd(qreg[ks], kf, sacc);
            }
            coopMatStore(sacc, sred, wbase, 16u, gl_CooperativeMatrixLayoutRowMajor);
        }
        barrier();

        // ---- reduce wave partials, apply mask, block max (shuffle reduce) ----
        {
            uint row = tid >> 3u;     // 0..31: qm*16 + m
            uint sub = tid & 7u;
            uint qmx = row >> 4u;
            uint r16 = row & 15u;
            uint tt = r16 & 3u;
            uint hh = r16 >> 2u;
            uint t = (2u * qg + qmx) * 4u + tt;
            uint qpos = pc.pos0 + t;
            uint roff = qmx * 4u * WS + r16 * 16u;
            float local = -1e30f;
            [[unroll]] for (uint j = 0u; j < 2u; ++j) {
                uint n = sub + j * 8u;
                uint kvpos = kvb + n;
                float s = sred[roff + n] + sred[roff + WS + n] +
                          sred[roff + 2u * WS + n] + sred[roff + 3u * WS + n];
                s *= pc.scale;
                bool ok = (t < pc.T) && (kvpos < pc.seq_kv) && (kvpos <= qpos) &&
                          (pc.sliding == 0u || ((qpos - kvpos) < pc.sliding));
                if (!ok) s = -1e30f;
                sred[roff + n] = s; // in-place masked/scaled score in qm's wd=0 slice
                local = max(local, s);
            }
            local = max(local, subgroupShuffleXor(local, 1u));
            local = max(local, subgroupShuffleXor(local, 2u));
            local = max(local, subgroupShuffleXor(local, 4u));
            if (sub == 0u) smax[row] = local;
        }
        barrier();

        // ---- update running row max + rescale factor alpha = exp(m_old - m_new) ----
        if (tid < 32u) {
            float m = smax[tid];
            float mold = srowmax[tid];
            float mnew = max(mold, m);
            float alpha = 1.0f;
            if (mnew > mold) alpha = exp(mold - mnew);
            srowalpha[tid] = alpha;
            srowmax[tid] = mnew;
            srowsum[tid] *= alpha;
        }
        barrier();

        // ---- rescale resident O fragments directly in registers (zero LDS/barriers) ----
        bool any_rescale = false;
        uint qbase = qm * 16u;
        [[unroll]] for (uint r = 0u; r < 16u; ++r) {
            if (srowalpha[qbase + r] != 1.0f) any_rescale = true;
        }
        if (any_rescale) {
            uint rpar = lane >> 4u;
            float a[8];
            [[unroll]] for (uint k = 0u; k < 8u; ++k)
                a[k] = srowalpha[qbase + 2u * k + rpar];
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt)
                [[unroll]] for (uint k = 0u; k < 8u; ++k)
                    oacc[nt][k] = oacc[nt][k] * a[k];
        }

        // ---- exp/P into shared f16 (wd 0..1 waves of each qm handle 16 rows), and
        //      load V block with all 256 threads (disjoint shared regions) ----
        if (wd < 2u) {
            uint li = wd * 32u + lane;
            uint row = li >> 2u;
            uint chunk = li & 3u;
            uint grow = qm * 16u + row;
            float mnew = srowmax[grow];
            float pv[4];
            float psum = 0.0f;
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                uint n = chunk * 4u + j;
                float s = sred[qm * 4u * WS + row * 16u + n];
                float p = (s > -1e29f) ? exp(s - mnew) : 0.0f;
                pv[j] = p;
                psum += p;
            }
            sp4[grow * 6u + chunk] = f16vec4(float16_t(pv[0]), float16_t(pv[1]),
                                             float16_t(pv[2]), float16_t(pv[3]));
            // exact left-to-right chunk sum order: ((p0+p1)+p2)+p3
            uint gb = lane & ~3u;
            float p1 = subgroupShuffle(psum, gb + 1u);
            float p2 = subgroupShuffle(psum, gb + 2u);
            float p3 = subgroupShuffle(psum, gb + 3u);
            if (chunk == 0u) {
                srowsum[grow] += ((psum + p1) + p2) + p3;
            }
        }
        for (uint idx = tid; idx < 16u * QCH; idx += 256u) {
            uint r = idx / QCH;
            uint c = idx % QCH;
            uint kvpos = kvb + r;
            f16vec4 v = f16vec4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kvpos < pc.seq_kv) v = v4[((pc.kv_row_off + kvpos) * 2u + kh) * QCH + c];
            skv4[r * PADV + c] = v;
        }
        barrier();

        // ---- PV into persistent f32 O fragments (each (qm, wd) uses its own P slice) ----
        {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pf;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> vf;
            coopMatLoad(pf, sp4, qm * 96u, 6u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                uint off = wd * DSV + nt * 4u;
                coopMatLoad(vf, skv4, off, PADV, gl_CooperativeMatrixLayoutRowMajor);
                oacc[nt] = coopMatMulAdd(pf, vf, oacc[nt]);
            }
        }
        barrier();
    }
    barrier();
    if (tid < 32u) {
        float l = srowsum[tid];
        srowsum[tid] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
    barrier();

    // ---- store O fragments, normalize, write global ----
    [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
        coopMatStore(oacc[nt], sred, wbase, 16u, gl_CooperativeMatrixLayoutRowMajor);
        barrier();
        for (uint idx = tid; idx < 8u * 256u; idx += 256u) {
            uint w = idx >> 8u;
            uint rem = idx & 255u;
            uint wq = w >> 2u;
            uint wdw = w & 3u;
            uint row = rem >> 4u;
            uint n = rem & 15u;
            uint tt = row & 3u;
            uint t = (2u * qg + wq) * 4u + tt;
            if (t < pc.T) {
                uint hh = row >> 2u;
                uint h = kh * 4u + hh;
                uint d = wdw * DSUB + nt * 16u + n;
                o[((t * 8u + h) * DIM) + d] = sred[w * WS + rem] * srowsum[wq * 16u + row];
            }
        }
        barrier();
    }
}
