import numpy as np
import matplotlib.pyplot as plt

from modulation.qam import QAMOpenCL
from waveforms.ofdm import OFDM


def main():

    rng = np.random.default_rng(42)

    qam = QAMOpenCL(64)

    ofdm = OFDM(
        fft_size=1024,
        cp_size=72,
        subcarrier_spacing=15_000,
        num_subcarriers=600,
        backend="gpu"
    )

    num_ofdm_symbols = 14

    num_symbols = (
        num_ofdm_symbols *
        ofdm.num_subcarriers
    )

    bits = rng.integers(
        0,
        2,
        size=num_symbols * qam.bits_per_symbol,
        dtype=np.uint8
    )

    symbols, kernel_time = qam.modulate(bits)

    waveform, grid, padding = ofdm.modulate(symbols)

    recovered = ofdm.demodulate(
        waveform,
        padding
    )

    np.testing.assert_allclose(
        symbols,
        recovered,
        atol=1e-5,
        rtol=1e-5
    )

    print(f"FFT size: {ofdm.fft_size}")
    print(f"CP size: {ofdm.cp_size}")
    print(f"Subcarriers: {ofdm.num_subcarriers}")
    print(f"OFDM symbols: {grid.shape[0]}")

    print(
        f"Sample rate: "
        f"{ofdm.sample_rate / 1e6:.2f} MHz"
    )

    print(
        f"Occupied bandwidth: "
        f"{ofdm.occupied_bandwidth / 1e6:.2f} MHz"
    )

    print(
        f"Symbol duration: "
        f"{ofdm.symbol_duration * 1e6:.2f} us"
    )

    print(
        f"Waveform samples: {len(waveform):,}"
    )

    print(
        f"PAPR: {ofdm.papr(waveform):.2f} dB"
    )

    print("OFDM round-trip validation passed")

    t = ofdm.time_axis(waveform)

    plt.figure(figsize=(12, 5))

    plt.plot(t * 1e3, waveform.real, label="I")
    plt.plot(t * 1e3, waveform.imag, label="Q")

    plt.xlabel("Time (ms)")
    plt.ylabel("Amplitude")
    plt.title("64-QAM OFDM Waveform")
    plt.legend()
    plt.grid()

    plt.show()


if __name__ == "__main__":
    main()