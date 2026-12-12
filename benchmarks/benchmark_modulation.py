import time
import numpy as np

SYMBOL_COUNTS = [
    1_024,
    10_000,
    100_000,
    1_000_000,
    10_000_000
]

WARMUP_ITERATIONS = 3
BENCHMARK_ITERATIONS = 10


def benchmark_modulation(
    modulator,
    cpu_function,
    modulation_name,
    bits_per_symbol,
    num_symbols,
    rng
):
    """
    Benchmark a modulation algorithm on CPU and GPU.

    Parameters
    ----------
    modulator : object
        OpenCL modulation implementation.
    cpu_function : callable
        CPU reference implementation.
    modulation_name : str
        Name of the modulation scheme.
    bits_per_symbol : int
        Number of bits represented by each symbol.
    num_symbols : int
        Number of output symbols to generate.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    dict
        Execution times, throughput and speedup.
    """

    bits = rng.integers(
        0,
        2,
        size=num_symbols * bits_per_symbol,
        dtype=np.uint8
    )

    cpu_times = []
    gpu_times = []
    kernel_times = []

    # Warm up CPU and GPU
    for _ in range(WARMUP_ITERATIONS):
        cpu_function(bits)
        modulator.modulate(bits)

    # Benchmark CPU
    for _ in range(BENCHMARK_ITERATIONS):
        start = time.perf_counter()

        cpu_symbols = cpu_function(bits)

        cpu_times.append(
            time.perf_counter() - start
        )

    # Benchmark GPU
    for _ in range(BENCHMARK_ITERATIONS):
        start = time.perf_counter()

        gpu_symbols, kernel_time = modulator.modulate(bits)

        gpu_times.append(
            time.perf_counter() - start
        )

        kernel_times.append(kernel_time)

    # Validate output
    assert cpu_symbols.shape == (num_symbols,)
    assert gpu_symbols.shape == (num_symbols,)

    np.testing.assert_allclose(
        cpu_symbols,
        gpu_symbols,
        atol=1e-6,
        rtol=1e-6
    )

    # Calculate median execution times
    cpu_time = np.median(cpu_times)
    gpu_time = np.median(gpu_times)
    kernel_time = np.median(kernel_times)

    return {
        "num_symbols": num_symbols,
        "modulation": modulation_name,
        "bits_per_symbol": bits_per_symbol,

        "cpu_time": cpu_time,
        "gpu_time": gpu_time,
        "kernel_time": kernel_time,

        "cpu_throughput": num_symbols / cpu_time / 1e6,
        "gpu_throughput": num_symbols / gpu_time / 1e6,
        "kernel_throughput": num_symbols / kernel_time / 1e6,

        "cpu_gbps": len(bits) / cpu_time / 1e9,
        "gpu_gbps": len(bits) / gpu_time / 1e9,

        "speedup": cpu_time / gpu_time
    }


def run_benchmark(
    modulator,
    cpu_function,
    modulation_name,
    bits_per_symbol
):
    """Benchmark a modulation scheme across all sizes."""

    rng = np.random.default_rng(42)

    return [
        benchmark_modulation(
            modulator,
            cpu_function,
            modulation_name,
            bits_per_symbol,
            num_symbols,
            rng
        )
        for num_symbols in SYMBOL_COUNTS
    ]


def print_results(results):
    """Print results as a Markdown table."""

    print("## Results\n")

    print(
        "| Symbols | Modulation | CPU (MSym/s) "
        "| GPU (MSym/s) | Speedup |"
    )

    print(
        "| ---: | --- | ---: | ---: | ---: |"
    )

    for result in results:
        print(
            f"| {result['num_symbols']:,} "
            f"| {result['modulation']} "
            f"| {result['cpu_throughput']:.2f} "
            f"| {result['gpu_throughput']:.2f} "
            f"| {result['speedup']:.2f}x |"
        )