from modulation.qam import QAMOpenCL, qam_cpu
from functools import partial
from benchmarks.benchmark_modulation import (
    run_benchmark,
    print_results
)


def main():
    results = run_benchmark(
        modulator=QAMOpenCL(64),
        cpu_function=partial(qam_cpu, order=64),
        modulation_name="64-QAM",
        bits_per_symbol=6
    )

    print_results(results)


if __name__ == "__main__":
    main()