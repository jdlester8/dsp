from modulation.qam import QAMOpenCL, qam_cpu
from functools import partial
from benchmarks.benchmark_modulation import (
    run_benchmark,
    print_results
)


def main():
    results = run_benchmark(
        modulator=QAMOpenCL(16),
        cpu_function=partial(qam_cpu, order=16),
        modulation_name="16-QAM",
        bits_per_symbol=4
    )

    print_results(results)


if __name__ == "__main__":
    main()