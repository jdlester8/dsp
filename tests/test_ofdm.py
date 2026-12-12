import numpy as np
import pytest

from waveforms.ofdm import OFDM
from modulation.qam import qam_cpu


@pytest.fixture
def ofdm():

    return OFDM(
        fft_size=1024,
        cp_size=72,
        num_subcarriers=600,
        backend="cpu"
    )


def test_round_trip(ofdm):

    rng = np.random.default_rng(42)

    bits = rng.integers(
        0,
        2,
        size=8400 * 6,
        dtype=np.uint8
    )

    symbols = qam_cpu(bits, order=64)

    waveform, grid, padding = ofdm.modulate(symbols)

    recovered = ofdm.demodulate(
        waveform,
        padding
    )

    np.testing.assert_allclose(
        recovered,
        symbols,
        atol=1e-5,
        rtol=1e-5
    )


def test_cyclic_prefix(ofdm):

    rng = np.random.default_rng(42)

    samples = (
        rng.standard_normal((14, 1024))
        + 1j * rng.standard_normal((14, 1024))
    ).astype(np.complex64)

    result = ofdm.add_cyclic_prefix(samples)

    assert result.shape == (14, 1096)

    np.testing.assert_array_equal(
        result[:, :72],
        samples[:, -72:]
    )

    np.testing.assert_array_equal(
        ofdm.remove_cyclic_prefix(result),
        samples
    )


def test_resource_grid(ofdm):

    symbols = np.ones(
        8400,
        dtype=np.complex64
    )

    grid, padding = ofdm.map_subcarriers(symbols)

    assert grid.shape == (14, 1024)
    assert padding == 0

    # DC subcarrier must remain unused.
    assert np.all(grid[:, 0] == 0)

    # Nyquist bin must remain unused.
    assert np.all(grid[:, 512] == 0)

    assert np.count_nonzero(grid) == 8400


def test_padding(ofdm):

    symbols = np.ones(
        1000,
        dtype=np.complex64
    )

    waveform, grid, padding = ofdm.modulate(symbols)

    assert padding == 200
    assert grid.shape == (2, 1024)

    recovered = ofdm.demodulate(
        waveform,
        padding
    )

    assert len(recovered) == 1000

    np.testing.assert_allclose(
        recovered,
        symbols,
        atol=1e-5
    )


def test_waveform_length(ofdm):

    symbols = np.ones(
        8400,
        dtype=np.complex64
    )

    waveform, _, _ = ofdm.modulate(symbols)

    assert len(waveform) == 14 * (1024 + 72)


def test_cpu_gpu_equivalence(ofdm):

    gpu = OFDM(
        fft_size=1024,
        cp_size=72,
        num_subcarriers=600,
        backend="gpu"
    )

    rng = np.random.default_rng(42)

    bits = rng.integers(
        0,
        2,
        size=8400 * 6,
        dtype=np.uint8
    )

    symbols = qam_cpu(bits, order=64)

    cpu_waveform, _, _ = ofdm.modulate(symbols)
    gpu_waveform, _, padding = gpu.modulate(symbols)

    np.testing.assert_allclose(
        cpu_waveform,
        gpu_waveform,
        atol=1e-5,
        rtol=1e-5
    )

    recovered = gpu.demodulate(
        gpu_waveform,
        padding
    )

    np.testing.assert_allclose(
        recovered,
        symbols,
        atol=1e-5,
        rtol=1e-5
    )