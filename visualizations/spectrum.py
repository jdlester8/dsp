import matplotlib.pyplot as plt
import numpy as np

def plot_frequency_domain(signal, fs):
    N = len(signal)

    spectrum = np.fft.fftshift(
        np.fft.fft(signal, norm="ortho")
    )

    frequencies = np.fft.fftshift(
        np.fft.fftfreq(N, d=1 / fs)
    )

    magnitude = np.abs(spectrum)

    magnitude_db = 20 * np.log10(
        magnitude + 1e-12
    )

    plt.figure(figsize=(12, 4))

    plt.stem(frequencies / 1e6, magnitude_db)

    plt.xlabel("Frequency (MHz)")
    plt.ylabel("Magnitude (dB)")
    plt.title("OFDM Frequency-Domain Spectrum")

    plt.ylim(-60, 5)
    plt.grid(True)
    plt.show()