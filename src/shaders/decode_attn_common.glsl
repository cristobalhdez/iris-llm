#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require
// Fast decode attention (T=1): WG=128 (4 wave32, one wave per GQA query head), one WG per
// (kv_head, KV split). Each lane owns D/32 dims; online softmax partials written to global.
// Q [T,NH,D] f32; K/V cache [seq,NKV,D] f16; partial O [splits,NH,D] f32; partial ml [splits,NH,2] f32.
layout(local_size_x = 128) in;
layout(std430, binding = 0) readonly buffer Qb { vec4 q4[]; };
layout(std430, binding = 1) readonly buffer Kb { uvec4 k4[]; };
layout(std430, binding = 2) readonly buffer Vb { uvec4 v4[]; };
layout(std430, binding = 3) writeonly buffer PO { vec4 po4[]; };
layout(std430, binding = 4) writeonly buffer PML { vec2 pml[]; };
layout(push_constant) uniform PC {
    uint pos0;
    uint seq_kv;
    uint sliding;
    uint splits;
    uint NKV;
    uint NH;
    float scale;
    uint q_t;
    uint kv_row_off;
} pc;

const uint D = DEC_ATTN_D;
const uint SUB = D / 32u;       // dims per lane (8 or 16)
const uint SUB4 = SUB / 4u;     // vec4 f32 per lane (2 or 4)
const uint KV4L = SUB / 8u;     // uvec4 f16 per lane (1 or 2)
const uint D4 = D / 4u;         // vec4 per f32 row
const uint D8 = D / 8u;         // uvec4 per f16 row

float f16_to_f32(uint h) {
    uint sign = (h & 0x8000u) << 16u;
    uint exp = (h >> 10u) & 31u;
    uint mant = h & 1023u;
    uint nbits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    uint sbits = sign | floatBitsToUint(float(mant) * (1.0 / 16777216.0));
    uint ibits = sign | 0x7F800000u | (mant << 13u);
    uint outb = (exp == 0u) ? sbits : ((exp == 31u) ? ibits : nbits);
    return uintBitsToFloat(outb);
}

void main() {
    uint tid = gl_LocalInvocationIndex;
    uint wave = tid >> 5u;
    uint lane = tid & 31u;
    uint wg = gl_WorkGroupID.x;
    uint kh = wg / pc.splits;
    uint split = wg % pc.splits;
    uint gqa = pc.NH / pc.NKV;
    uint h = kh * gqa + wave;
    uint qpos = pc.pos0;
    uint lo = 0u;
    if (pc.sliding != 0u && qpos + 1u > pc.sliding) lo = qpos + 1u - pc.sliding;
    uint end = min(qpos + 1u, pc.seq_kv);
    uint len = (end > lo) ? (end - lo) : 0u;
    uint chunk = (len + pc.splits - 1u) / pc.splits;
    uint s0 = lo + split * chunk;
    uint s1 = min(lo + len, s0 + chunk);

    // Load Q chunk for this lane
    float qv[SUB];
    uint qrow = (pc.q_t * pc.NH + h) * D4 + lane * SUB4;
    [[unroll]] for (uint j = 0u; j < SUB4; ++j) {
        vec4 v = q4[qrow + j];
        qv[j * 4u + 0u] = v.x;
        qv[j * 4u + 1u] = v.y;
        qv[j * 4u + 2u] = v.z;
        qv[j * 4u + 3u] = v.w;
    }
    float o[SUB];
    [[unroll]] for (uint i = 0u; i < SUB; ++i) o[i] = 0.0f;
    float m = -1e30f;
    float l = 0.0f;
    for (uint kv = s0; kv < s1; ++kv) {
        uint kbase = ((pc.kv_row_off + kv) * pc.NKV + kh) * D8 + lane * KV4L;
        float kf[SUB];
        [[unroll]] for (uint j = 0u; j < KV4L; ++j) {
            uvec4 w = k4[kbase + j];
            kf[j * 8u + 0u] = f16_to_f32(w.x & 0xFFFFu);
            kf[j * 8u + 1u] = f16_to_f32(w.x >> 16u);
            kf[j * 8u + 2u] = f16_to_f32(w.y & 0xFFFFu);
            kf[j * 8u + 3u] = f16_to_f32(w.y >> 16u);
            kf[j * 8u + 4u] = f16_to_f32(w.z & 0xFFFFu);
            kf[j * 8u + 5u] = f16_to_f32(w.z >> 16u);
            kf[j * 8u + 6u] = f16_to_f32(w.w & 0xFFFFu);
            kf[j * 8u + 7u] = f16_to_f32(w.w >> 16u);
        }
        float dotp = 0.0f;
        [[unroll]] for (uint i = 0u; i < SUB; ++i) dotp += qv[i] * kf[i];
        dotp += subgroupShuffle(dotp, lane ^ 16u);
        dotp += subgroupShuffle(dotp, lane ^ 8u);
        dotp += subgroupShuffle(dotp, lane ^ 4u);
        dotp += subgroupShuffle(dotp, lane ^ 2u);
        dotp += subgroupShuffle(dotp, lane ^ 1u);
        float score = dotp * pc.scale;
        float mnew = max(m, score);
        float alpha = (m > -1e29f) ? exp(m - mnew) : 0.0f;
        float p = exp(score - mnew);
        l = l * alpha + p;
        uint vbase = ((pc.kv_row_off + kv) * pc.NKV + kh) * D8 + lane * KV4L;
        float vf[SUB];
        [[unroll]] for (uint j = 0u; j < KV4L; ++j) {
            uvec4 w = v4[vbase + j];
            vf[j * 8u + 0u] = f16_to_f32(w.x & 0xFFFFu);
            vf[j * 8u + 1u] = f16_to_f32(w.x >> 16u);
            vf[j * 8u + 2u] = f16_to_f32(w.y & 0xFFFFu);
            vf[j * 8u + 3u] = f16_to_f32(w.y >> 16u);
            vf[j * 8u + 4u] = f16_to_f32(w.z & 0xFFFFu);
            vf[j * 8u + 5u] = f16_to_f32(w.z >> 16u);
            vf[j * 8u + 6u] = f16_to_f32(w.w & 0xFFFFu);
            vf[j * 8u + 7u] = f16_to_f32(w.w >> 16u);
        }
        [[unroll]] for (uint i = 0u; i < SUB; ++i) o[i] = o[i] * alpha + p * vf[i];
        m = mnew;
    }
    uint orow = (split * pc.NH + h) * D4 + lane * SUB4;
    [[unroll]] for (uint j = 0u; j < SUB4; ++j) {
        po4[orow + j] = vec4(o[j * 4u + 0u], o[j * 4u + 1u], o[j * 4u + 2u], o[j * 4u + 3u]);
    }
    if (lane == 0u) pml[split * pc.NH + h] = vec2(m, l);
}
