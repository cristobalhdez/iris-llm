// ggml GELU_FP16 lookup (same as gelu_mul.comp); expects buffer binding `tab[]` declared by includer.
uint f32_to_f16_bits(float f) {
    uint x = floatBitsToUint(f);
    uint sign = (x >> 16) & 0x8000u;
    int e = int((x >> 23) & 0xFFu) - 127;
    uint mant = x & 0x7FFFFFu;
    if (e == 128) return sign | 0x7C00u | (mant != 0u ? 0x0200u : 0u);
    if (e > 15) return sign | 0x7C00u;
    if (e < -14) {
        if (e < -25) return sign;
        uint m = 0x800000u | mant;
        uint ush = uint(13 + (-14 - e));
        uint k = m >> ush;
        uint rem = m & ((1u << ush) - 1u);
        uint hw = 1u << (ush - 1u);
        if (rem > hw || (rem == hw && (k & 1u) != 0u)) k += 1u;
        return sign | k;
    }
    uint hexp = uint(e + 15);
    uint hmant = mant >> 13;
    uint rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hmant & 1u) != 0u)) {
        hmant += 1u;
        if (hmant == 0x400u) { hmant = 0u; hexp += 1u; if (hexp >= 31u) return sign | 0x7C00u; }
    }
    return sign | (hexp << 10) | hmant;
}
float f16_to_f32_bits(uint h) {
    uint sign = (h & 0x8000u) << 16;
    uint exp = (h >> 10) & 0x1Fu;
    uint mant = h & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return uintBitsToFloat(sign);
        float v = float(mant) * (1.0 / 16777216.0);
        return (sign != 0u) ? -v : v;
    }
    if (exp == 31u) return uintBitsToFloat(sign | 0x7F800000u | (mant << 13));
    return uintBitsToFloat(sign | ((exp + 112u) << 23) | (mant << 13));
}
float gelu_table(float x) {
    if (x <= -10.0f) return 0.0f;
    if (x >= 10.0f) return x;
    uint h = f32_to_f16_bits(x);
    uint word = tab[h >> 1];
    uint hv = ((h & 1u) != 0u) ? (word >> 16) : (word & 0xFFFFu);
    return f16_to_f32_bits(hv);
}
