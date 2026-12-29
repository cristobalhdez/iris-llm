#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_cooperative_matrix : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
// Single-pass online-softmax FlashAttention-2 prefill kernel V4 (opt-in IRIS_FA2_ONLINE_V4=1).
// Built on V3 (Br=32, 2 query M16 tiles per WG, 2x KV DRAM reuse) with two changes;
// per-block arithmetic/order per query group is identical to V3, so V4 is bit-identical
// (bitdiff = 0) to IRIS_FA2_ONLINE_V3=1:
//  1. Fused softmax (C+D+E in one stage, 2 barriers/iter saved): thread (row, sub) keeps
//     its 2 score columns s0/s1 in registers, shuffle-reduces the block max with zero
//     barriers (no smax[32], no tid<32 single-wave update stage), computes P, the exact
//     V3 left-to-right 4-element chunk sums ((p0+p1)+p2)+p3 and the running
//     (m, l, alpha) update ((srowsum*alpha) + chunk-total, same association) in registers.
//  2. K/V register prefetch: V[kvb] is prefetched into pfv[] registers BEFORE the QK WMMA
//     and K[kvb+16] into pfk[] BEFORE the PV WMMA, hiding 100% of the KV global DRAM
//     latency behind cooperative-matrix compute.
// Barriers per KV iteration: 3 on the last block, 4 otherwise (V3: 6 + prologue):
//   (1) after QK coopMatStore: QK partials visible AND skv4 free to overwrite with pfv;
//   (2) after fused softmax + pfv -> skv4 store: sp4, row stats AND skv4 = V[kvb] ready;
//   (3) after PV coopMatMulAdd: PV done reading sp4/skv4;
//   (4) after pfk -> skv4 store: skv4 = K[kvb+16] ready for the next QK (skipped on the
//       last block).
// LDS d512 = 16*130*8 (skv4 16,640) + 8*256*4 (sred 8,192) + 2*96*8 (sp4 1,536)
//          + 3*32*4 (scalars 384; smax[32] removed) = 26,752 B (2 WGs x 8 = 16 waves/WGP)
// LDS d256 = 16*66*8 (8,448) + 8,192 + 1,536 + 384 = 18,560 B (3 WGs x 8 = 24 waves/WGP)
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
    uint ntiles;   // ceil(T / 4): 4-token query tiles (grouped in pairs, Br = 32)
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
const uint NPF = (16u * QCH) / 256u; // K/V prefetch f16vec4 registers per thread (8 or 4)

shared f16vec4 skv4[16u * PADV];  // Q staging (sequential qm=0/qm=1), then shared K/V tile
shared float sred[2u * 4u * WS];  // per (qm, wd) QK partials; O store
shared f16vec4 sp4[2u * 16u * 6u];// P 16x16 f16 per qm, padded stride 6 f16vec4
shared float srowmax[32u];
shared float srowsum[32u];
shared float srowalpha[32u];
// (V3's smax[32] removed: every thread holds the exact block max in a register after
//  the subgroupShuffleXor reduce, so the LDS array + its 128 B are gone.)

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint wave = tid >> 5u;
    uint lane = tid & 31u;
    uint qm = wave >> 2u;          // query group 0 or 1
    uint wd = wave & 3u;           // split-D wave 0..3
    uint wbase = wave * WS;
    uint x = gl_WorkGroupID.x;
    uint ngroups = (pc.ntiles + 1u) >> 1u; // 2 query tiles per group
    // Heavy-first LPT causal scheduling with interleaved KV heads (grid.x = ngroups * 2, n_kv == 2):
    // launches the deepest causal tails first so all WGPs drain together on 1-block tiles (bit-exact).
    uint kh = x & 1u;
    uint qg = (ngroups - 1u) - (x >> 1u);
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

    // ---- preload the first K block: consumed by the first iteration's QK WMMA ----
    if (kb0 < kv_end) {
        for (uint idx = tid; idx < 16u * QCH; idx += 256u) {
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
        f16vec4 pfv[NPF]; // V[kvb] registers, consumed after the fused softmax
        f16vec4 pfk[NPF]; // K[kvb+16] registers, consumed after the PV WMMA

        // ---- K/V register prefetch (the V4 perf feature): V[kvb] -> pfv[] before
        //      the QK WMMA and K[kvb+16] -> pfk[] before the PV WMMA, hiding the KV
        //      global DRAM latency behind cooperative-matrix compute ----
        [[unroll]] for (uint j = 0u; j < NPF; ++j) {
            uint idx = tid + j * 256u;
            uint r = idx / QCH;
            uint c = idx % QCH;
            uint kvpos = kvb + r;
            f16vec4 v = f16vec4(0.0f, 0.0f, 0.0f, 0.0f);
            if (kvpos < pc.seq_kv) v = v4[((pc.kv_row_off + kvpos) * 2u + kh) * QCH + c];
            pfv[j] = v;
        }
        if (has_next) {
            [[unroll]] for (uint j = 0u; j < NPF; ++j) {
                uint idx = tid + j * 256u;
                uint r = idx / QCH;
                uint c = idx % QCH;
                uint kvpos = kvb + 16u + r;
                f16vec4 v = f16vec4(0.0f, 0.0f, 0.0f, 0.0f);
                if (kvpos < pc.seq_kv) v = k4[((pc.kv_row_off + kvpos) * 2u + kh) * QCH + c];
                pfk[j] = v;
            }
        }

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
        barrier(); // (1) QK partials visible in sred; QK done reading skv4

        // ---- fused softmax C+D+E in registers (zero extra barriers, zero smax[32]):
        //      thread (row, sub) owns the 2 contiguous columns n0 = 2*sub, n1 = n0+1;
        //      all 8 threads of a row live in the same wave32 ((tid>>5) == (row>>2)) ----
        {
            uint row = tid >> 3u;     // 0..31: qm*16 + m
            uint sub = tid & 7u;
            uint qmx = row >> 4u;
            uint r16 = row & 15u;
            uint tt = r16 & 3u;
            uint t = (2u * qg + qmx) * 4u + tt;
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
            // every thread of the row now holds the exact block max in `local`
            float mold = srowmax[row];
            float mnew = max(mold, local);
            float alpha = 1.0f;
            if (mnew > mold) alpha = exp(mold - mnew);
            float p0 = (s0 > -1e29f) ? exp(s0 - mnew) : 0.0f;
            float p1 = (s1 > -1e29f) ? exp(s1 - mnew) : 0.0f;
            // exact V3 left-to-right 4-element chunk sum ((p0+p1)+p2)+p3, chunk = sub>>1
            uint eb = lane & ~1u;
            float p2 = subgroupShuffle(p0, eb + 1u);
            float p3 = subgroupShuffle(p1, eb + 1u);
            float csum = ((p0 + p1) + p2) + p3;
            if ((sub & 1u) == 0u)
                sp4[row * 6u + (sub >> 1u)] = f16vec4(float16_t(p0), float16_t(p1),
                                                      float16_t(p2), float16_t(p3));
            // NOTE: the cross-lane shuffles below MUST be executed by all 8 lanes of the
            // row (outside any divergence): lanes rb+2/4/6 are exec-masked off inside
            // `if (sub == 0u)`, so reading their `csum` there would return garbage.
            uint rb = lane & ~7u;
            float c1 = subgroupShuffle(csum, rb + 2u);
            float c2 = subgroupShuffle(csum, rb + 4u);
            float c3 = subgroupShuffle(csum, rb + 6u);
            if (sub == 0u) {
                srowalpha[row] = alpha;
                srowmax[row] = mnew;
                // V3's exact two-step rounding (stage D then stage E): the *= alpha
                // product is rounded through an LDS store, read back, and only then
                // the 4-chunk total is added (also via LDS RMW). `precise`
                // (NoContraction) keeps the backend from contracting the multiply
                // and the add into a single fma, which skips the product's
                // intermediate rounding and shows up as a 1-ULP diff on shapes with
                // alpha < 1 (>= 3 KV blocks).
                precise float prod = srowsum[row] * alpha;
                srowsum[row] = prod;
                float srun = srowsum[row];
                precise float upd = srun + (((csum + c1) + c2) + c3);
                srowsum[row] = upd;
            }
        }

        // ---- publish the prefetched V[kvb] registers into skv4 (disjoint from the
        //      fused softmax's sred reads and sp4/srowstats writes) ----
        [[unroll]] for (uint j = 0u; j < NPF; ++j) {
            uint idx = tid + j * 256u;
            uint r = idx / QCH;
            uint c = idx % QCH;
            skv4[r * PADV + c] = pfv[j];
        }
        barrier(); // (2) sp4 + srowalpha/srowmax/srowsum + skv4 = V[kvb] all visible
#ifdef FA2_ROWSTATS
        if (kvb == kb0 && tid < 32u) o[96u + tid] = srowmax[tid]; // block-0 max
#endif

        // ---- rescale resident O fragments directly in registers (zero LDS/barriers;
        //      uses srowalpha BEFORE PV adds pf*vf, identical to V3) ----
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
        barrier(); // (3) PV done reading sp4 and skv4

        // ---- publish the prefetched K[kvb+16] registers into skv4 for the next
        //      iteration's QK WMMA (skipped on the last block) ----
        if (has_next) {
            [[unroll]] for (uint j = 0u; j < NPF; ++j) {
                uint idx = tid + j * 256u;
                uint r = idx / QCH;
                uint c = idx % QCH;
                skv4[r * PADV + c] = pfk[j];
            }
            barrier(); // (4) skv4 = K[kvb+16] ready for the next QK
        }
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
#ifdef FA2_ROWSTATS
    if (tid < 32u) {
        o[tid] = srowsum[tid];          // 1/l (post-normalization)
        o[32u + tid] = srowalpha[tid];  // last block alpha
        o[64u + tid] = srowmax[tid];    // final running max
    }
#endif
}
