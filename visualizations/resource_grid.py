import matplotlib.pyplot as plt
import numpy as np

def plot_resource_grid(grid):
    shifted = np.fft.fftshift(grid, axes=1)

    plt.figure(figsize=(10, 6))

    plt.imshow(
        np.abs(shifted).T,
        aspect="auto",
        origin="lower",
        interpolation="nearest",
        cmap="viridis"
    )

    plt.xlabel("OFDM Symbol")
    plt.ylabel("Shifted Subcarrier Index")
    plt.title("OFDMA Resource Grid")

    plt.colorbar(label="Symbol Magnitude")
    plt.show()