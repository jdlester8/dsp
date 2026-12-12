from modulation.qpsk import QPSKOpenCL, qpsk_cpu

from benchmarks.benchmark_modulation import (
    run_benchmark,
    print_results
)


def main():
    results = run_benchmark(
        modulator=QPSKOpenCL(),
        cpu_function=qpsk_cpu,
        modulation_name="QPSK",
        bits_per_symbol=2
    )

    print_results(results)


if __name__ == "__main__":
    main()