__kernel void qpsk_modulate(
    __global const uchar *bits,
    __global float2 *symbols,
    const uint num_symbols
) {
    size_t i = get_global_id(0);

    if (i >= num_symbols)
        return;

    const float scale = 0.70710678118f;

    float real = (1.0f - 2.0f * bits[2 * i]) * scale;
    float imag = (1.0f - 2.0f * bits[2 * i + 1]) * scale;

    symbols[i] = (float2)(real, imag);
}