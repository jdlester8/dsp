import matplotlib.pyplot as plt

def plot_spectrogram(signal, fs):
    plt.figure(figsize=(12, 5))

    plt.specgram(
        signal,
        NFFT=64,
        Fs=fs,
        noverlap=48,
        sides="twosided",
        cmap="viridis",
        scale="dB"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Frequency (Hz)")
    plt.title("OFDM Spectrogram")

    plt.colorbar(label="PSD (dB/Hz)")
    plt.show()