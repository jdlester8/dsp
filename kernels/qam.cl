inline int bit_sign(uchar bit)
{
    return 1 - 2 * (int)bit;
}

inline float qam_axis(
    __global const uchar *bits,
    const uint axis,
    const uint axis_bits
) {
    int amplitude = 1;

    for (int k = (int)axis_bits - 1; k >= 1; k--) {
        int level = 1 << (axis_bits - k);

        amplitude = level -
            bit_sign(bits[2 * k + axis]) * amplitude;
    }

    return (float)(
        bit_sign(bits[axis]) * amplitude
    );
}

__kernel void qam_modulate(
    __global const uchar *bits,
    __global float2 *symbols,
    const uint num_symbols,
    const uint bits_per_symbol,
    const float normalization
) {
    uint i = get_global_id(0);

    if (i >= num_symbols)
        return;

    uint axis_bits = bits_per_symbol / 2;

    __global const uchar *symbol_bits =
        bits + (size_t)i * bits_per_symbol;

    float real = qam_axis(
        symbol_bits, 0, axis_bits
    );

    float imag = qam_axis(
        symbol_bits, 1, axis_bits
    );

    symbols[i] = (float2)(
        real * normalization,
        imag * normalization
    );
}