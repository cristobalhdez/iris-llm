#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
// Single-KV-read batched split-K decode attention (IRIS_BATCH_VERIFY_ATTN=1, T <= 8).
// WG = 256 (8 wave32) = 4 GQA query heads x 2 token halves; wave = hq + half*4.
// Each wave holds BT query tokens in registers (BT=4 for D=256, BT=2 for D=512) and
// loops the union of the tokens' legacy split-K ranges for its (kh, split), loading
// each K/V row once (unpackHalf2x16) and updating every token whose EXACT legacy
// range covers kv. Per-token arithmetic mirrors decode_attn_common.glsl step for step
// (same dot order, shuffle xor 16..1, alpha guard, o rescale) -> bitdiff=0 per token.
// Output layout: po4[((t*splits_max + split)*NH + h)*D4 + lane*SUB4 + j],
//                pml[(t*splits_max + split)*NH + h] = vec2(m, l).
// Grid: (NKV * splits_max, ceil(T / (2*BT)), 1). Tokens with split >= splits_t
// write nothing; tokens with split < splits_t but an empty range write the legacy
// empty partial (m=-1e30, l=0, o=0).
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer Qb { vec4 q4[]; };
layout(std430, binding = 1) readonly buffer Kb { uvec4 k4[]; };
layout(std430, binding = 2) readonly buffer Vb { uvec4 v4[]; };
layout(std430, binding = 3) writeonly buffer PO { vec4 po4[]; };
layout(std430, binding = 4) writeonly buffer PML { vec2 pml[]; };
layout(push_constant) uniform PC {
    uint pos0;
    uint seq_kv;
    uint sliding;
    uint splits_max;
    uint NKV;
    uint NH;
    uint T;
    float scale;
    uint kv_row_off;
} pc;

const uint D = DEC_ATTN_D;
const uint SUB = D / 32u;       // dims per lane (8 or 16)
const uint SUB4 = SUB / 4u;     // vec4 f32 per lane (2 or 4)
const uint KV4L = SUB / 8u;     // uvec4 f16 per lane (1 or 2)
const uint D4 = D / 4u;         // vec4 per f32 row
const uint D8 = D / 8u;         // uvec4 per f16 row
const uint BT = (DEC_ATTN_D == 512u) ? 2u : 4u;

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint wave = tid >> 5u;
    uint lane = tid & 31u;
    uint hq = wave & 3u;          // GQA query head within kh
    uint half_ = wave >> 2u;      // token half (0 or 1)
    uint gqa = pc.NH / pc.NKV;
    uint wg = gl_WorkGroupID.x;
    uint kh = wg / pc.splits_max;
    uint split = wg % pc.splits_max;
    uint h = kh * gqa + hq;
    uint t0 = (gl_WorkGroupID.y * 2u + half_) * BT;

    float qv[BT * SUB];
    float ov[BT * SUB];
    float m[BT];
    float l[BT];
    uint s0[BT];
    uint s1[BT];
    uint nsp[BT];                 // splits_t (0 for out-of-range tokens)
    [[unroll]] for (uint i = 0u; i < BT; ++i) {
        uint t = t0 + i;
        uint pos_t = pc.pos0 + t;
        uint lo = 0u;
        if (pc.sliding != 0u && pos_t + 1u > pc.sliding) lo = pos_t + 1u - pc.sliding;
        uint end = min(pos_t + 1u, pc.seq_kv);
        uint len = (end > lo) ? (end - lo) : 0u;
        uint splits_t = min(64u, max(1u, (len + 31u) / 32u));
        if (len > 0u && splits_t > len) splits_t = len;
        uint chunk_t = (len + splits_t - 1u) / splits_t;
        uint a = lo + split * chunk_t;
        uint b = min(lo + len, a + chunk_t);
        bool inrange = (t < pc.T) && (split < splits_t) && (a < b);
        nsp[i] = (t < pc.T) ? splits_t : 0u;
        s0[i] = inrange ? a : 0xFFFFFFFFu;
        s1[i] = inrange ? b : 0u;
        m[i] = -1e30f;
        l[i] = 0.0f;
        [[unroll]] for (uint k = 0u; k < SUB; ++k) ov[i * SUB + k] = 0.0f;
        if (t < pc.T) {
            uint qrow = (t * pc.NH + h) * D4 + lane * SUB4;
            [[unroll]] for (uint j = 0u; j < SUB4; ++j) {
                vec4 v = q4[qrow + j];
                qv[i * SUB + j * 4u + 0u] = v.x;
                qv[i * SUB + j * 4u + 1u] = v.y;
                qv[i * SUB + j * 4u + 2u] = v.z;
                qv[i * SUB + j * 4u + 3u] = v.w;
            }
        } else {
            [[unroll]] for (uint k = 0u; k < SUB; ++k) qv[i * SUB + k] = 0.0f;
        }
    }

    // Union of the legacy per-token [s0_t, s1_t) ranges for this (kh, split).
    uint kv_lo = 0xFFFFFFFFu;
    uint kv_hi = 0u;
    [[unroll]] for (uint i = 0u; i < BT; ++i) {
        if (s0[i] < s1[i]) {
            kv_lo = min(kv_lo, s0[i]);
            kv_hi = max(kv_hi, s1[i]);
        }
    }

    for (uint kv = kv_lo; kv < kv_hi; ++kv) {
        uint kbase = ((pc.kv_row_off + kv) * pc.NKV + kh) * D8 + lane * KV4L;
        float kf[SUB];
        [[unroll]] for (uint j = 0u; j < KV4L; ++j) {
            uvec4 w = k4[kbase + j];
            vec2 p0 = unpackHalf2x16(w.x);
            vec2 p1 = unpackHalf2x16(w.y);
            vec2 p2 = unpackHalf2x16(w.z);
            vec2 p3 = unpackHalf2x16(w.w);
            kf[j * 8u + 0u] = p0.x;
            kf[j * 8u + 1u] = p0.y;
            kf[j * 8u + 2u] = p1.x;
            kf[j * 8u + 3u] = p1.y;
            kf[j * 8u + 4u] = p2.x;
            kf[j * 8u + 5u] = p2.y;
            kf[j * 8u + 6u] = p3.x;
            kf[j * 8u + 7u] = p3.y;
        }
        float pw[BT];
        float al[BT];
        uint upd[BT];
        [[unroll]] for (uint i = 0u; i < BT; ++i) {
            uint act = (kv >= s0[i] && kv < s1[i]) ? 1u : 0u;
            upd[i] = act;
            pw[i] = 0.0f;
            al[i] = 0.0f;
            if (act != 0u) {
                float dotp = 0.0f;
                [[unroll]] for (uint k = 0u; k < SUB; ++k) dotp += qv[i * SUB + k] * kf[k];
                dotp += subgroupShuffle(dotp, lane ^ 16u);
                dotp += subgroupShuffle(dotp, lane ^ 8u);
                dotp += subgroupShuffle(dotp, lane ^ 4u);
                dotp += subgroupShuffle(dotp, lane ^ 2u);
                dotp += subgroupShuffle(dotp, lane ^ 1u);
                float score = dotp * pc.scale;
                float mnew = max(m[i], score);
                float alpha = (m[i] > -1e29f) ? exp(m[i] - mnew) : 0.0f;
                float p = exp(score - mnew);
                l[i] = l[i] * alpha + p;
                pw[i] = p;
                al[i] = alpha;
                m[i] = mnew;
            }
        }
        uint vbase = ((pc.kv_row_off + kv) * pc.NKV + kh) * D8 + lane * KV4L;
        float vf[SUB];
        [[unroll]] for (uint j = 0u; j < KV4L; ++j) {
            uvec4 w = v4[vbase + j];
            vec2 p0 = unpackHalf2x16(w.x);
            vec2 p1 = unpackHalf2x16(w.y);
            vec2 p2 = unpackHalf2x16(w.z);
            vec2 p3 = unpackHalf2x16(w.w);
            vf[j * 8u + 0u] = p0.x;
            vf[j * 8u + 1u] = p0.y;
            vf[j * 8u + 2u] = p1.x;
            vf[j * 8u + 3u] = p1.y;
            vf[j * 8u + 4u] = p2.x;
            vf[j * 8u + 5u] = p2.y;
            vf[j * 8u + 6u] = p3.x;
            vf[j * 8u + 7u] = p3.y;
        }
        [[unroll]] for (uint i = 0u; i < BT; ++i) {
            if (upd[i] != 0u) {
                [[unroll]] for (uint k = 0u; k < SUB; ++k)
                    ov[i * SUB + k] = ov[i * SUB + k] * al[i] + pw[i] * vf[k];
            }
        }
    }

    [[unroll]] for (uint i = 0u; i < BT; ++i) {
        if (split < nsp[i]) {
            uint t = t0 + i;
            uint orow = ((t * pc.splits_max + split) * pc.NH + h) * D4 + lane * SUB4;
            [[unroll]] for (uint j = 0u; j < SUB4; ++j) {
                po4[orow + j] = vec4(ov[i * SUB + j * 4u + 0u], ov[i * SUB + j * 4u + 1u],
                                     ov[i * SUB + j * 4u + 2u], ov[i * SUB + j * 4u + 3u]);
            }
            if (lane == 0u)
                pml[(t * pc.splits_max + split) * pc.NH + h] = vec2(m[i], l[i]);
        }
    }
}
