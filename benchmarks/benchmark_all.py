import numpy as np
from functools import partial
from modulation.qpsk import QPSKOpenCL, qpsk_cpu
from modulation.qam import QAMOpenCL, qam_cpu
from benchmarks.benchmark_modulation import (
    SYMBOL_COUNTS,
    benchmark_modulation,
    print_results
)
from visualizations.benchmark import plot_benchmarks

def main():

    modulators = [
        (QPSKOpenCL(), qpsk_cpu, "QPSK", 2),
        (QAMOpenCL(16), partial(qam_cpu, order=16), "16-QAM", 4),
        (QAMOpenCL(64), partial(qam_cpu, order=64), "64-QAM", 6),
        (QAMOpenCL(256), partial(qam_cpu, order=256), "256-QAM", 8)
    ]

    rng = np.random.default_rng(42)
    results = []

    for num_symbols in SYMBOL_COUNTS:

        for modulator, cpu_function, name, bps in modulators:

            result = benchmark_modulation(
                modulator=modulator,
                cpu_function=cpu_function,
                modulation_name=name,
                bits_per_symbol=bps,
                num_symbols=num_symbols,
                rng=rng
            )

            results.append(result)

    print_results(results)
    plot_benchmarks(
        results,
        save=True,
        show=True
    )


if __name__ == "__main__":
    main()