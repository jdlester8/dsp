import matplotlib.pyplot as plt
import numpy as np

def plot_time_domain(signal, fs):
    time = np.arange(len(signal)) / fs

    plt.figure(figsize=(12, 4))

    plt.plot(time * 1e6, signal.real, label="I")
    plt.plot(time * 1e6, signal.imag, label="Q")

    plt.xlabel("Time (µs)")
    plt.ylabel("Amplitude")
    plt.title("OFDM Time-Domain Signal")

    plt.legend()
    plt.grid(True)
    plt.show()