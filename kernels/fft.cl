#define PI 3.14159265358979323846f

// Complex multiplication
inline float2 complex_mul(float2 a, float2 b)
{
    return (float2)(
        a.x * b.x - a.y * b.y,
        a.x * b.y + a.y * b.x
    );
}

// Reorder input using bit reversal
__kernel void bit_reverse(
    __global const float2 *input,
    __global float2 *output,
    const uint n,
    const uint log_n
) {
    uint i = get_global_id(0);

    if (i >= n)
        return;

    uint reversed = 0;
    uint value = i;

    for (uint bit = 0; bit < log_n; bit++) {
        reversed = (reversed << 1) | (value & 1);
        value >>= 1;
    }

    output[reversed] = input[i];
}

// Execute one FFT butterfly stage
__kernel void fft_stage(
    __global float2 *data,
    const uint n,
    const uint stage,
    const int inverse
) {
    uint i = get_global_id(0);

    if (i >= n / 2)
        return;

    uint half_size = 1u << (stage - 1);
    uint size = half_size * 2;

    uint group = i / half_size;
    uint k = i % half_size;

    uint index1 = group * size + k;
    uint index2 = index1 + half_size;

    float direction = inverse ? 1.0f : -1.0f;

    float angle =
        direction * 2.0f * PI * k / size;

    float2 twiddle = (float2)(
        cos(angle),
        sin(angle)
    );

    float2 a = data[index1];
    float2 b = complex_mul(data[index2], twiddle);

    data[index1] = a + b;
    data[index2] = a - b;
}

// Normalize IFFT output
__kernel void normalize(
    __global float2 *data,
    const uint n
) {
    uint i = get_global_id(0);

    if (i >= n)
        return;

    data[i] /= (float)n;
}