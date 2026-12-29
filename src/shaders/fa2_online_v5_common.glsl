#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
// Single-pass online-softmax FlashAttention-2 prefill kernel V5 (opt-in IRIS_FA2_ONLINE_V5=1).
// Built on V4 with 2x query tiling per WG (Br=64 query rows = 16 tokens x 4 GQA heads via
// WG=512 = 16 wave32 = 4 query groups x 4 split-D waves), halving global KV cache DRAM traffic
// (from ~4.30 GB to ~2.15 GB per 4k D=512 full-attention layer on Radeon 780M DDR5 UMA) and
// halving per-thread K/V prefetch registers (NPF=4 for D=512, NPF=2 for D=256).
// Per-block arithmetic and rounding order per query row are identical to V3/V4 (bitdiff = 0).
//
// LDS d512 = 16*130*8 (skv4 16,640) + 16*256*4 (sred 16,384) + 4*96*8 (sp4 3,072)
//          + 3*64*4 (scalars 768) = 36,864 B (1 WG x 16 = 16 waves/WGP, same wave occupancy as V4)
// LDS d256 = 16*66*8 (8,448) + 16,384 + 3,072 + 768 = 28,672 B (2 WGs x 16 = 32 waves/WGP)
layout(local_size_x = 512) in;

layout(std430, binding = 0) readonly buffer Qb { vec4 q4[]; };      // [T, 8, D] f32
layout(std430, binding = 1) readonly buffer Kb { f16vec4 k4[]; };   // KV cache K f16
layout(std430, binding = 2) readonly buffer Vb { f16vec4 v4[]; };   // KV cache V f16
layout(std430, binding = 3) writeonly buffer Ob { float o[]; };     // [T, 8, D] f32

layout(push_constant) uniform PC {
    uint T;
    uint seq_kv;
    uint pos0;
    uint sliding;
    uint ntiles;   // ceil(T / 4): 4-token query tiles (grouped in quads, Br = 64 = 16 tokens)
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
const uint NPF = (16u * QCH) / 512u; // K/V prefetch f16vec4 registers per thread (4 for D=512, 2 for D=256)

shared f16vec4 skv4[16u * PADV];   // Q staging (sequential qm=0..3), then shared K/V tile
shared float sred[4u * 4u * WS];   // per (qm, wd) QK partials; O store (16 waves x 256 floats)
shared f16vec4 sp4[4u * 16u * 6u]; // P 16x16 f16 per qm, padded stride 6 f16vec4
shared float srowmax[64u];
shared float srowsum[64u];
shared float srowalpha[64u];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint wave = tid >> 5u;         // 0..15
    uint lane = tid & 31u;         // 0..31
    uint qm = wave >> 2u;          // query group 0..3
    uint wd = wave & 3u;           // split-D wave 0..3
    uint wbase = wave * WS;
    uint x = gl_WorkGroupID.x;
    uint ngroups = (pc.ntiles + 3u) >> 2u; // 4 query tiles (16 tokens) per group
    // Heavy-first LPT causal scheduling with interleaved KV heads (grid.x = ngroups * 2, n_kv == 2).
    uint kh = x & 1u;
    uint qg = (ngroups - 1u) - (x >> 1u);

    if (tid < 64u) {
        srowmax[tid] = -1e30f;
        srowsum[tid] = 0.0f;
        srowalpha[tid] = 1.0f;
    }

    // ---- stage Q for query groups 0..3 through skv4; each qm preloads its own qreg[KSTEPS] ----
    coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qreg[KSTEPS];
    for (uint qmg = 0u; qmg < 4u; ++qmg) {
        uint tbase = (4u * qg + qmg) * 4u;
        for (uint idx = tid; idx < 16u * QCH; idx += 512u) {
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

    // ---- shared KV block range across all 4 query groups (16 tokens) ----
    uint t0_first = (4u * qg) * 4u;
    uint tmax_last = min(t0_first + 15u, pc.T - 1u);
    uint qfirst = pc.pos0 + t0_first;
    uint qlast = pc.pos0 + tmax_last;
    uint kvstart = 0u;
    if (pc.sliding != 0u && qfirst + 1u > pc.sliding) kvstart = qfirst + 1u - pc.sliding;
    uint kb0 = kvstart & ~15u;
    uint kv_end = min(qlast + 1u, pc.seq_kv);

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> oacc[NT];
    [[unroll]] for (uint nt = 0u; nt < NT; ++nt)
        oacc[nt] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    // ---- preload the first K block ----
    if (kb0 < kv_end) {
        for (uint idx = tid; idx < 16u * QCH; idx += 512u) {
            uint r = idx / QCH;
            uint c = idx % QCH;
            uint kvpos = kb0 + r;
            f16vec4 v = f16vec4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kvpos < pc.seq_kv) v = k4[((pc.kv_row_off + kvpos) * 2u + kh) * QCH + c];
            skv4[r * PADV + c] = v;
        }
        barrier();
    }

    // ================= SINGLE PASS: online softmax =================
    for (uint kvb = kb0; kvb < kv_end; kvb += 16u) {
        const bool has_next = (kvb + 16u) < kv_end;
        f16vec4 pfv[NPF];
        f16vec4 pfk[NPF];

        [[unroll]] for (uint j = 0u; j < NPF; ++j) {
            uint idx = tid + j * 512u;
            uint r = idx / QCH;
            uint c = idx % QCH;
            uint kvpos = kvb + r;
            f16vec4 v = f16vec4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kvpos < pc.seq_kv) v = v4[((pc.kv_row_off + kvpos) * 2u + kh) * QCH + c];
            pfv[j] = v;
        }
        if (has_next) {
            [[unroll]] for (uint j = 0u; j < NPF; ++j) {
                uint idx = tid + j * 512u;
                uint r = idx / QCH;
                uint c = idx % QCH;
                uint kvpos = kvb + 16u + r;
                f16vec4 v = f16vec4(0.0f, 0.0f, 0.0f, 0.0f);
                if (kvpos < pc.seq_kv) v = k4[((pc.kv_row_off + kvpos) * 2u + kh) * QCH + c];
                pfk[j] = v;
            }
        }

        // ---- QK WMMA partials ----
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
        barrier(); // (1) QK partials visible in sred; QK done reading skv4

        // ---- fused softmax C+D+E across all 64 rows (64 rows x 8 threads/row = 512 threads) ----
        {
            uint row = tid >> 3u;     // 0..63: qm*16 + r16
            uint sub = tid & 7u;
            uint qmx = row >> 4u;     // 0..3
            uint r16 = row & 15u;
            uint tt = r16 & 3u;
            uint t = (4u * qg + qmx) * 4u + tt;
            uint qpos = pc.pos0 + t;
            uint roff = qmx * 4u * WS + r16 * 16u;
            uint n0 = 2u * sub;
            uint n1 = n0 + 1u;
            precise float s0 = -1e30f;
            precise float s1 = -1e30f;
            {
                uint kvpos = kvb + n0;
                s0 = sred[roff + n0] + sred[roff + WS + n0] +
                     sred[roff + 2u * WS + n0] + sred[roff + 3u * WS + n0];
                s0 *= pc.scale;
                bool ok0 = (t < pc.T) && (kvpos < pc.seq_kv) && (kvpos <= qpos) &&
                           (pc.sliding == 0u || ((qpos - kvpos) < pc.sliding));
                if (!ok0) s0 = -1e30f;
            }
            {
                uint kvpos = kvb + n1;
                s1 = sred[roff + n1] + sred[roff + WS + n1] +
                     sred[roff + 2u * WS + n1] + sred[roff + 3u * WS + n1];
                s1 *= pc.scale;
                bool ok1 = (t < pc.T) && (kvpos < pc.seq_kv) && (kvpos <= qpos) &&
                           (pc.sliding == 0u || ((qpos - kvpos) < pc.sliding));
                if (!ok1) s1 = -1e30f;
            }
            float local = max(s0, s1);
            local = max(local, subgroupShuffleXor(local, 1u));
            local = max(local, subgroupShuffleXor(local, 2u));
            local = max(local, subgroupShuffleXor(local, 4u));
            float mold = srowmax[row];
            float mnew = max(mold, local);
            float alpha = 1.0f;
            if (mnew > mold) alpha = exp(mold - mnew);
            float p0 = (s0 > -1e29f) ? exp(s0 - mnew) : 0.0f;
            float p1 = (s1 > -1e29f) ? exp(s1 - mnew) : 0.0f;
            uint eb = lane & ~1u;
            float p2 = subgroupShuffle(p0, eb + 1u);
            float p3 = subgroupShuffle(p1, eb + 1u);
            float csum = ((p0 + p1) + p2) + p3;
            if ((sub & 1u) == 0u)
                sp4[row * 6u + (sub >> 1u)] = f16vec4(float16_t(p0), float16_t(p1),
                                                      float16_t(p2), float16_t(p3));
            uint rb = lane & ~7u;
            float c1 = subgroupShuffle(csum, rb + 2u);
            float c2 = subgroupShuffle(csum, rb + 4u);
            float c3 = subgroupShuffle(csum, rb + 6u);
            if (sub == 0u) {
                srowalpha[row] = alpha;
                srowmax[row] = mnew;
                precise float prod = srowsum[row] * alpha;
                srowsum[row] = prod;
                float srun = srowsum[row];
                precise float upd = srun + (((csum + c1) + c2) + c3);
                srowsum[row] = upd;
            }
        }

        // ---- publish prefetched V[kvb] into skv4 ----
        [[unroll]] for (uint j = 0u; j < NPF; ++j) {
            uint idx = tid + j * 512u;
            uint r = idx / QCH;
            uint c = idx % QCH;
            skv4[r * PADV + c] = pfv[j];
        }
        barrier(); // (2) sp4 + srowstats + skv4 = V[kvb] visible

        // ---- rescale resident O fragments in registers ----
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

        // ---- PV WMMA ----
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
        barrier(); // (3) PV done reading sp4 and skv4

        if (has_next) {
            [[unroll]] for (uint j = 0u; j < NPF; ++j) {
                uint idx = tid + j * 512u;
                uint r = idx / QCH;
                uint c = idx % QCH;
                skv4[r * PADV + c] = pfk[j];
            }
            barrier(); // (4) skv4 = K[kvb+16] ready
        }
    }
    barrier();
    if (tid < 64u) {
        float l = srowsum[tid];
        srowsum[tid] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
    barrier();

    // ---- store O fragments, normalize, write global ----
    [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
        coopMatStore(oacc[nt], sred, wbase, 16u, gl_CooperativeMatrixLayoutRowMajor);
        barrier();
        for (uint idx = tid; idx < 16u * 256u; idx += 512u) {
            uint w = idx >> 8u;
            uint rem = idx & 255u;
            uint wq = w >> 2u;
            uint wdw = w & 3u;
            uint row = rem >> 4u;
            uint n = rem & 15u;
            uint tt = row & 3u;
            uint t = (4u * qg + wq) * 4u + tt;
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
