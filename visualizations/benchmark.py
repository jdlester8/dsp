import numpy as np
import matplotlib.pyplot as plt


COLORS = {
    "QPSK": "tab:blue",
    "16-QAM": "tab:orange",
    "64-QAM": "tab:green",
    "256-QAM": "tab:red"
}


def group_results(results):
    """Group benchmark results by modulation scheme."""

    groups = {}

    for result in results:
        name = result["modulation"]
        groups.setdefault(name, []).append(result)

    for group in groups.values():
        group.sort(key=lambda r: r["num_symbols"])

    return groups


def plot_speedup(results):
    """Plot GPU speedup versus workload size."""

    fig, ax = plt.subplots(figsize=(10, 6))

    for name, group in group_results(results).items():

        symbols = [r["num_symbols"] for r in group]
        speedup = [r["speedup"] for r in group]

        ax.plot(
            symbols,
            speedup,
            marker="o",
            label=name,
            color=COLORS.get(name)
        )

    ax.axhline(
        y=1.0,
        color="gray",
        linestyle="--",
        label="Break-even"
    )

    ax.set_xscale("log")
    ax.set_xlabel("Number of Symbols")
    ax.set_ylabel("GPU Speedup (×)")
    ax.set_title("GPU Speedup vs. Workload Size")

    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    return fig


def plot_symbol_throughput(results):
    """Compare CPU and GPU symbol throughput."""

    fig, ax = plt.subplots(figsize=(10, 6))

    max_symbols = max(
        r["num_symbols"] for r in results
    )

    selected = [
        r for r in results
        if r["num_symbols"] == max_symbols
    ]

    names = [r["modulation"] for r in selected]

    cpu = [r["cpu_throughput"] for r in selected]
    gpu = [r["gpu_throughput"] for r in selected]

    x = np.arange(len(names))
    width = 0.35

    cpu_bars = ax.bar(
        x - width / 2,
        cpu,
        width,
        label="CPU",
        color="tab:blue"
    )

    gpu_bars = ax.bar(
        x + width / 2,
        gpu,
        width,
        label="GPU",
        color="tab:green"
    )

    ax.bar_label(cpu_bars, fmt="%.2f", padding=3)
    ax.bar_label(gpu_bars, fmt="%.2f", padding=3)

    ax.set_xticks(x, names)
    ax.set_ylabel("Throughput (MSym/s)")

    ax.set_title(
        f"Symbol Throughput ({max_symbols:,} Symbols)"
    )

    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    ax.margins(y=0.15)

    fig.tight_layout()

    return fig


def plot_bit_throughput(results):
    """Compare CPU and GPU modulation bit throughput."""

    fig, ax = plt.subplots(figsize=(10, 6))

    max_symbols = max(
        r["num_symbols"] for r in results
    )

    selected = [
        r for r in results
        if r["num_symbols"] == max_symbols
    ]

    names = [r["modulation"] for r in selected]

    cpu = [r["cpu_gbps"] for r in selected]
    gpu = [r["gpu_gbps"] for r in selected]

    x = np.arange(len(names))
    width = 0.35

    cpu_bars = ax.bar(
        x - width / 2,
        cpu,
        width,
        label="CPU",
        color="tab:blue"
    )

    gpu_bars = ax.bar(
        x + width / 2,
        gpu,
        width,
        label="GPU",
        color="tab:green"
    )

    ax.bar_label(cpu_bars, fmt="%.3f", padding=3)
    ax.bar_label(gpu_bars, fmt="%.3f", padding=3)

    ax.set_xticks(x, names)
    ax.set_ylabel("Throughput (Gbps)")

    ax.set_title(
        f"Bit Throughput ({max_symbols:,} Symbols)"
    )

    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    ax.margins(y=0.15)

    fig.tight_layout()

    return fig


def plot_execution_time(results):
    """Compare CPU and GPU execution times."""

    fig, ax = plt.subplots(figsize=(12, 7))

    for name, group in group_results(results).items():

        symbols = [r["num_symbols"] for r in group]

        cpu = [
            r["cpu_time"] * 1e3
            for r in group
        ]

        gpu = [
            r["gpu_time"] * 1e3
            for r in group
        ]

        ax.plot(
            symbols,
            cpu,
            marker="o",
            linestyle="--",
            color=COLORS.get(name),
            label=f"{name} CPU"
        )

        ax.plot(
            symbols,
            gpu,
            marker="s",
            linestyle="-",
            color=COLORS.get(name),
            label=f"{name} GPU"
        )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Number of Symbols")
    ax.set_ylabel("Execution Time (ms)")
    ax.set_title("CPU vs. GPU Execution Time")

    ax.legend(ncol=2)
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()

    return fig


def plot_kernel_throughput(results):
    """Compare kernel-only and end-to-end GPU throughput."""

    fig, ax = plt.subplots(figsize=(12, 7))

    for name, group in group_results(results).items():

        symbols = [r["num_symbols"] for r in group]

        kernel = [
            r["kernel_throughput"]
            for r in group
        ]

        gpu = [
            r["gpu_throughput"]
            for r in group
        ]

        ax.plot(
            symbols,
            kernel,
            marker="o",
            linestyle="--",
            color=COLORS.get(name),
            label=f"{name} Kernel"
        )

        ax.plot(
            symbols,
            gpu,
            marker="s",
            linestyle="-",
            color=COLORS.get(name),
            label=f"{name} End-to-End"
        )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Number of Symbols")
    ax.set_ylabel("Throughput (MSym/s)")
    ax.set_title("GPU Kernel vs. End-to-End Throughput")

    ax.legend(ncol=2)
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()

    return fig


from pathlib import Path


def plot_benchmarks(
    results,
    save=False,
    output_dir="results/plots",
    show=True
):
    """
    Generate all modulation benchmark visualizations.

    Parameters
    ----------
    results : list[dict]
        Benchmark measurements.
    save : bool
        Save figures as PNG files.
    output_dir : str
        Directory for saved figures.
    show : bool
        Display Matplotlib windows.

    Returns
    -------
    dict
        Generated Matplotlib figures.
    """

    figures = {
        "speedup": plot_speedup(results),
        "symbol_throughput": plot_symbol_throughput(results),
        "bit_throughput": plot_bit_throughput(results),
        "execution_time": plot_execution_time(results),
        "kernel_throughput": plot_kernel_throughput(results)
    }

    if save:
        directory = Path(output_dir)

        directory.mkdir(
            parents=True,
            exist_ok=True
        )

        for name, fig in figures.items():

            fig.savefig(
                directory / f"{name}.png",
                dpi=300,
                bbox_inches="tight"
            )

    if show:
        plt.show()

    return figures