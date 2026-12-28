#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
// Single-pass online-softmax FlashAttention-2 prefill kernel (opt-in IRIS_FA2_ONLINE=1).
// WMMA F16, wave32 required subgroup, WG=128 = 4 waves.
// Tile: M=16 = 4 GQA heads x 4 query tokens (one KV head / WG). D split across 4 waves.
// One KV-block loop: load K -> QK -> running row max / alpha rescale of O -> P -> load V -> PV.
// No global score cache and no second pass over K/scores.
// FP32 online-softmax state: running row max srowmax/m_i, rescale factor
// alpha = exp(m_old - m_new), denominator srowsum/l_i and the persistent
// coopmat<float> O_i accumulator all stay fp32 across every BN=16 K-tile; masked
// (causal + sliding-window) scores are excluded with the -1e30 sentinel before the
// max/exp, and normalization by l_i happens once at the very end in fp32. Only the
// normalized P_ij block (exp(s - m_new) in [0,1]) is cast to fp16 for coopMatMulAdd.
// Consequently single-K-tile rows (T<=16) are bit-identical to the two-pass kernel;
// multi-K-tile rows differ only by fp16 P quantization at the running max (blocks
// after the row-max block already use the final max and match bit-for-bit).
layout(local_size_x = 128) in;

layout(std430, binding = 0) readonly buffer Qb { vec4 q4[]; };      // [T, 8, D] f32
layout(std430, binding = 1) readonly buffer Kb { f16vec4 k4[]; };   // KV cache K f16
layout(std430, binding = 2) readonly buffer Vb { f16vec4 v4[]; };   // KV cache V f16
layout(std430, binding = 3) writeonly buffer Ob { float o[]; };     // [T, 8, D] f32

layout(push_constant) uniform PC {
    uint T;
    uint seq_kv;
    uint pos0;
    uint sliding;
    uint ntiles;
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
// Per-wave scratch tiles for rescaling O fragments (keeps d512 1 WG/CU, d256 2 WG/CU).
const uint OBATCH = (DIM == 512u) ? 4u : 2u;
const uint WS = OBATCH * 256u;  // per-wave sred slice stride (floats)

shared f16vec4 sq4[16u * PADV];
shared f16vec4 skv4[16u * PADV]; // aliased K then V per block
shared float sred[4u * WS];
shared f16vec4 sp4[16u * 6u]; // P 16x16 f16, padded stride 6 f16vec4
shared float srowmax[16u];
shared float srowsum[16u];
shared float srowalpha[16u];
shared float sS[16u * 16u]; // masked/scaled scores for current KV block
shared float srowtmp[128u];

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint wave = tid >> 5u;
    uint lane = tid & 31u;
    uint wbase = wave * WS;
    uint wg = gl_WorkGroupID.x;
    uint kh = wg / pc.ntiles;
    uint t0 = (wg % pc.ntiles) * 4u;

    if (tid < 16u) {
        srowmax[tid] = -1e30f;
        srowsum[tid] = 0.0f;
        srowalpha[tid] = 1.0f;
    }

    // ---- load Q tile [16 rows x D] -> shared f16 ----
    for (uint idx = tid; idx < 16u * QCH; idx += 128u) {
        uint m = idx / QCH;
        uint c = idx % QCH;
        uint tt = m & 3u;
        uint hh = m >> 2u;
        uint t = t0 + tt;
        vec4 v = vec4(0.0);
        if (t < pc.T) {
            uint h = kh * 4u + hh;
            v = q4[(t * 8u + h) * QCH + c];
        }
        sq4[m * PADV + c] = f16vec4(float16_t(v.x), float16_t(v.y),
                                    float16_t(v.z), float16_t(v.w));
    }
    barrier();

    // tile KV range [kv_start, kv_end) aligned down to 16
    uint tmax = min(t0 + 3u, pc.T - 1u);
    uint qfirst = pc.pos0 + t0;
    uint qlast = pc.pos0 + tmax;
    uint kv_start = 0u;
    if (pc.sliding != 0u && qfirst + 1u > pc.sliding) kv_start = qfirst + 1u - pc.sliding;
    uint kv_end = min(qlast + 1u, pc.seq_kv);
    uint kb0 = kv_start & ~15u;

    coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> oacc[NT];
    [[unroll]] for (uint nt = 0; nt < NT; ++nt)
        oacc[nt] = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);

    // ================= SINGLE PASS: online softmax =================
    for (uint kvb = kb0; kvb < kv_end; kvb += 16u) {
        // ---- load K block ----
        for (uint idx = tid; idx < 16u * QCH; idx += 128u) {
            uint r = idx / QCH;
            uint c = idx % QCH;
            uint kvpos = kvb + r;
            f16vec4 v = f16vec4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kvpos < pc.seq_kv) v = k4[((pc.kv_row_off + kvpos) * 2u + kh) * QCH + c];
            skv4[r * PADV + c] = v;
        }
        barrier();

        // ---- QK WMMA partials into shared per-wave slices ----
        {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> qa;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> kf;
            coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator> sacc;
            sacc = coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>(0.0);
            [[unroll]] for (int ks = 0; ks < int(KSTEPS); ++ks) {
                uint off = wave * DSV + uint(ks) * 4u;
                coopMatLoad(qa, sq4, off, PADV, gl_CooperativeMatrixLayoutRowMajor);
                coopMatLoad(kf, skv4, off, PADV, gl_CooperativeMatrixLayoutColumnMajor);
                sacc = coopMatMulAdd(qa, kf, sacc);
            }
            coopMatStore(sacc, sred, wbase, 16u, gl_CooperativeMatrixLayoutRowMajor);
        }
        barrier();

        // ---- reduce wave partials, apply mask, block max ----
        {
            uint row = tid >> 3u;
            uint sub = tid & 7u;
            uint tt = row & 3u;
            uint t = t0 + tt;
            uint hh = row >> 2u;
            uint qpos = pc.pos0 + t;
            uint roff = row * 16u;
            float local = -1e30f;
            [[unroll]] for (uint j = 0u; j < 2u; ++j) {
                uint n = sub + j * 8u;
                uint kvpos = kvb + n;
                float s = sred[roff + n] + sred[WS + roff + n] +
                          sred[2u * WS + roff + n] + sred[3u * WS + roff + n];
                s *= pc.scale;
                bool ok = (t < pc.T) && (kvpos < pc.seq_kv) && (kvpos <= qpos) &&
                          (pc.sliding == 0u || ((qpos - kvpos) < pc.sliding));
                if (!ok) s = -1e30f;
                sS[roff + n] = s;
                local = max(local, s);
            }
            srowtmp[tid] = local;
        }
        barrier();

        // ---- update running row max + rescale factor alpha = exp(m_old - m_new) ----
        if (tid < 16u) {
            float m = srowtmp[tid * 8u + 0u];
            [[unroll]] for (uint j = 1u; j < 8u; ++j) m = max(m, srowtmp[tid * 8u + j]);
            float mold = srowmax[tid];
            float mnew = max(mold, m);
            float alpha = 1.0f;
            if (mnew > mold) alpha = exp(mold - mnew);
            srowalpha[tid] = alpha;
            srowmax[tid] = mnew;
            srowsum[tid] *= alpha;
        }
        barrier();

        // ---- rescale resident O fragments in place (only rows whose max moved) ----
        bool any_rescale = false;
        [[unroll]] for (uint r = 0u; r < 16u; ++r) {
            if (srowalpha[r] != 1.0f) any_rescale = true;
        }
        if (any_rescale) {
            for (uint nt0 = 0u; nt0 < NT; nt0 += OBATCH) {
                [[unroll]] for (uint k = 0u; k < OBATCH; ++k)
                    coopMatStore(oacc[nt0 + k], sred, wbase + k * 256u, 16u,
                                 gl_CooperativeMatrixLayoutRowMajor);
                subgroupBarrier();
                [[unroll]] for (uint k = 0u; k < OBATCH * 8u; ++k) {
                    uint e = lane + k * 32u;
                    uint row = (e & 255u) >> 4u;
                    sred[wbase + e] *= srowalpha[row];
                }
                subgroupBarrier();
                [[unroll]] for (uint k = 0u; k < OBATCH; ++k)
                    coopMatLoad(oacc[nt0 + k], sred, wbase + k * 256u, 16u,
                                gl_CooperativeMatrixLayoutRowMajor);
                subgroupBarrier();
            }
        }

        // ---- exp/P into shared f16, and load V block (disjoint shared regions) ----
        if (tid < 64u) {
            uint row = tid >> 2u;
            uint chunk = tid & 3u;
            float mnew = srowmax[row];
            float pv[4];
            float psum = 0.0f;
            [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                uint n = chunk * 4u + j;
                float s = sS[row * 16u + n];
                float p = (s > -1e29f) ? exp(s - mnew) : 0.0f;
                pv[j] = p;
                psum += p;
            }
            sp4[row * 6u + chunk] = f16vec4(float16_t(pv[0]), float16_t(pv[1]),
                                            float16_t(pv[2]), float16_t(pv[3]));
            srowtmp[row * 4u + chunk] = psum;
        }
        for (uint idx = tid; idx < 16u * QCH; idx += 128u) {
            uint r = idx / QCH;
            uint c = idx % QCH;
            uint kvpos = kvb + r;
            f16vec4 v = f16vec4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kvpos < pc.seq_kv) v = v4[((pc.kv_row_off + kvpos) * 2u + kh) * QCH + c];
            skv4[r * PADV + c] = v;
        }
        barrier();

        if (tid < 16u) {
            srowsum[tid] += srowtmp[tid * 4u + 0u] + srowtmp[tid * 4u + 1u] +
                            srowtmp[tid * 4u + 2u] + srowtmp[tid * 4u + 3u];
        }

        // ---- PV into persistent f32 O fragments ----
        {
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA> pf;
            coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB> vf;
            coopMatLoad(pf, sp4, 0u, 6u, gl_CooperativeMatrixLayoutRowMajor);
            [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
                uint off = wave * DSV + nt * 4u;
                coopMatLoad(vf, skv4, off, PADV, gl_CooperativeMatrixLayoutRowMajor);
                oacc[nt] = coopMatMulAdd(pf, vf, oacc[nt]);
            }
        }
        barrier();
    }
    barrier();
    if (tid < 16u) {
        float l = srowsum[tid];
        srowsum[tid] = (l > 0.0f) ? (1.0f / l) : 0.0f;
    }
    barrier();

    // ---- store O fragments, normalize, write global ----
    [[unroll]] for (uint nt = 0u; nt < NT; ++nt) {
        coopMatStore(oacc[nt], sred, wbase, 16u, gl_CooperativeMatrixLayoutRowMajor);
        barrier();
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint w = idx >> 8u;
            uint rem = idx & 255u;
            uint row = rem >> 4u;
            uint n = rem & 15u;
            uint tt = row & 3u;
            uint t = t0 + tt;
            if (t < pc.T) {
                uint hh = row >> 2u;
                uint h = kh * 4u + hh;
                uint d = w * DSUB + nt * 16u + n;
                o[((t * 8u + h) * DIM) + d] = sred[w * WS + rem] * srowsum[row];
            }
        }
        barrier();
    }
}
