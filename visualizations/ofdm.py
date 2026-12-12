import numpy as np
import matplotlib.pyplot as plt


def plot_resource_grid(grid):
    """Visualize frequency-domain resource allocation."""

    shifted = np.fft.fftshift(
        grid,
        axes=1
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    image = ax.imshow(
        np.abs(shifted).T,
        aspect="auto",
        origin="lower",
        interpolation="nearest"
    )

    ax.set_xlabel("OFDM Symbol")
    ax.set_ylabel("Centered Subcarrier Bin")
    ax.set_title("OFDM Resource Grid")

    fig.colorbar(image, label="Magnitude")

    fig.tight_layout()

    return fig


def plot_spectrum(waveform, sample_rate):
    """Plot the normalized OFDM magnitude spectrum."""

    spectrum = np.fft.fftshift(
        np.fft.fft(waveform)
    )

    frequencies = np.fft.fftshift(
        np.fft.fftfreq(
            len(waveform),
            d=1 / sample_rate
        )
    )

    magnitude = np.abs(spectrum)

    magnitude /= max(
        np.max(magnitude),
        1e-12
    )

    magnitude_db = 20 * np.log10(
        np.maximum(magnitude, 1e-12)
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        frequencies / 1e6,
        magnitude_db
    )

    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Relative Magnitude (dB)")
    ax.set_title("OFDM Frequency Spectrum")
    ax.grid()

    fig.tight_layout()

    return fig


def plot_spectrogram(waveform, sample_rate):
    """Plot OFDM spectral content over time."""

    fig, ax = plt.subplots(figsize=(12, 5))

    _, _, _, image = ax.specgram(
        waveform,
        NFFT=256,
        Fs=sample_rate,
        noverlap=128,
        sides="twosided"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("OFDM Spectrogram")

    fig.colorbar(image, label="PSD (dB/Hz)")

    fig.tight_layout()

    return fig