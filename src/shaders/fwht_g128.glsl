// Shared exact block-128 FWHT butterfly (Walsh-Hadamard, caller-supplied scale).
// Matches fwht_butterfly128_f32 in src/iris_format.hpp bit-for-bit: identical stage
// order (in-register offsets 1,2 first, then cross-lane offsets 4..64), identical
// fp32 a+b / a-b expressions per butterfly pair, single caller-supplied scale at the
// end. Scales form the cancellation pair FWHT_SCALE_W=0.125 (weights, quantizer CPU)
// / FWHT_SCALE_A=0.0625 (activations, fwht_quantize_q4_act GPU): W*(H/8)*(H/16)x
// = W*(H^2/128)x = W x exactly. Requires GL_KHR_shader_subgroup_shuffle.
// Preconditions: one wave32 per 128-element group; lane l holds group elements
// 4*l .. 4*l+3 in v (x=4l, y=4l+1, z=4l+2, w=4l+3).
#ifndef FWHT_G128_GLSL
#define FWHT_G128_GLSL

void fwht_rotate128(inout vec4 v, uint lane, float scale) {
    // stage offset 1 (in-register): pairs (x,y) and (z,w)
    float t0 = v.x + v.y;
    float t1 = v.x - v.y;
    float t2 = v.z + v.w;
    float t3 = v.z - v.w;
    v.x = t0; v.y = t1; v.z = t2; v.w = t3;
    // stage offset 2 (in-register): pairs (x,z) and (y,w)
    t0 = v.x + v.z;
    t1 = v.x - v.z;
    t2 = v.y + v.w;
    t3 = v.y - v.w;
    v.x = t0; v.z = t1; v.y = t2; v.w = t3;
    // cross-lane stages: offsets 4, 8, 16, 32, 64 (partner lane = lane XOR mask)
    for (uint s = 0u; s < 5u; ++s) {
        uint mask = 1u << s;
        float a = subgroupShuffleXor(v.x, mask);
        float b = subgroupShuffleXor(v.y, mask);
        float c = subgroupShuffleXor(v.z, mask);
        float d = subgroupShuffleXor(v.w, mask);
        if ((lane & mask) == 0u) {
            // lower element of the pair: a' = a + b
            v.x += a; v.y += b; v.z += c; v.w += d;
        } else {
            // higher element of the pair: b' = a - b
            v.x = a - v.x; v.y = b - v.y; v.z = c - v.z; v.w = d - v.w;
        }
    }
    // caller-supplied exact power-of-two scale (cancellation pair with the quantizer)
    v *= scale;
}

#endif // FWHT_G128_GLSL
