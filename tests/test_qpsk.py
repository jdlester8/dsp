import numpy as np
import pytest

from modulation.qpsk import QPSKOpenCL, qpsk_cpu


@pytest.fixture(scope="module")
def gpu():
    return QPSKOpenCL()


def test_constellation(gpu):
    bits = np.array(
        [0, 0, 0, 1, 1, 0, 1, 1],
        dtype=np.uint8
    )

    expected = np.array([
         1 + 1j,
         1 - 1j,
        -1 + 1j,
        -1 - 1j
    ], dtype=np.complex64) / np.sqrt(2)

    actual, _ = gpu.modulate(bits)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-6
    )


@pytest.mark.parametrize("num_symbols", [
    1,
    100,
    1024,
    100_000
])
def test_cpu_gpu_equivalence(gpu, num_symbols):
    rng = np.random.default_rng(42)

    bits = rng.integers(
        0, 2,
        size=num_symbols * 2,
        dtype=np.uint8
    )

    expected = qpsk_cpu(bits)
    actual, _ = gpu.modulate(bits)

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-6
    )


def test_symbol_power(gpu):
    bits = np.array(
        [0, 0, 0, 1, 1, 0, 1, 1],
        dtype=np.uint8
    )

    symbols, _ = gpu.modulate(bits)

    power = np.abs(symbols) ** 2

    np.testing.assert_allclose(
        power,
        1.0,
        atol=1e-6
    )


@pytest.mark.parametrize("bits", [
    [],
    [0],
    [0, 1, 0]
])
def test_invalid_length(gpu, bits):
    with pytest.raises(ValueError):
        gpu.modulate(bits)