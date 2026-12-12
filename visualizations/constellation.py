import matplotlib.pyplot as plt

def plot_constellation(symbols):
    plt.figure(figsize=(6, 6))

    plt.scatter(
        symbols.real,
        symbols.imag,
        alpha=0.5
    )

    plt.axhline(0, color="gray")
    plt.axvline(0, color="gray")

    plt.xlabel("In-phase (I)")
    plt.ylabel("Quadrature (Q)")
    plt.title("QPSK Constellation")

    plt.axis("equal")
    plt.grid(True)
    plt.show()