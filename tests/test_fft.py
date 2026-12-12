import numpy as np
import pytest

from transforms.fft import FFTOpenCL


@pytest.fixture(scope="module")
def fft():
    return FFTOpenCL()


@pytest.mark.parametrize("n", [
    1, 2, 8, 64, 256, 1024, 4096
])
def test_fft(fft, n):

    rng = np.random.default_rng(42)

    signal = (
        rng.standard_normal(n)
        + 1j * rng.standard_normal(n)
    ).astype(np.complex64)

    expected = np.fft.fft(signal)
    actual, _ = fft.fft(signal)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-4,
        rtol=1e-5
    )


@pytest.mark.parametrize("n", [
    1, 8, 64, 1024, 4096
])
def test_ifft(fft, n):

    rng = np.random.default_rng(42)

    spectrum = (
        rng.standard_normal(n)
        + 1j * rng.standard_normal(n)
    ).astype(np.complex64)

    expected = np.fft.ifft(spectrum)
    actual, _ = fft.ifft(spectrum)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-5
    )


def test_round_trip(fft):

    rng = np.random.default_rng(42)

    signal = (
        rng.standard_normal(1024)
        + 1j * rng.standard_normal(1024)
    ).astype(np.complex64)

    spectrum, _ = fft.fft(signal)
    recovered, _ = fft.ifft(spectrum)

    np.testing.assert_allclose(
        recovered,
        signal,
        atol=1e-5
    )


@pytest.mark.parametrize("n", [0, 3, 100])
def test_invalid_length(fft, n):

    with pytest.raises(ValueError):
        fft.fft(np.zeros(n))