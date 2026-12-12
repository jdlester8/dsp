from pathlib import Path

import numpy as np
import pyopencl as cl


def validate_bits(
    bits: np.ndarray,
    bits_per_symbol: int
) -> np.ndarray:
    """Validate and prepare binary modulation input."""

    bits = np.asarray(bits)

    if bits.ndim != 1:
        raise ValueError("Bits must be a 1D array")

    if bits.size == 0:
        raise ValueError("Bits cannot be empty")

    if bits.size % bits_per_symbol != 0:
        raise ValueError(
            f"Bit count must be divisible by "
            f"{bits_per_symbol}"
        )

    if not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Bits must contain only 0 or 1")

    return np.ascontiguousarray(
        bits, dtype=np.uint8
    )


def qam_cpu(
    bits: np.ndarray,
    order: int
) -> np.ndarray:
    """
    Modulate bits using square Gray-coded QAM.

    Parameters
    ----------
    bits : np.ndarray
        One-dimensional binary input array.
    order : int
        Modulation order: 4, 16, 64 or 256.

    Returns
    -------
    np.ndarray
        Complex64 modulation symbols with normalized
        average constellation power.

    Raises
    ------
    ValueError
        If the modulation order or input bits are invalid.
    """

    if order not in (4, 16, 64, 256):
        raise ValueError("Unsupported QAM order")

    bits_per_symbol = order.bit_length() - 1
    axis_bits = bits_per_symbol // 2

    bits = validate_bits(bits, bits_per_symbol)

    grouped = bits.reshape(
        -1, bits_per_symbol
    ).astype(np.int16)

    signs = 1 - 2 * grouped

    def map_axis(axis):
        amplitude = 1

        for k in range(axis_bits - 1, 0, -1):
            level = 1 << (axis_bits - k)

            amplitude = (
                level
                - signs[:, 2 * k + axis] * amplitude
            )

        return signs[:, axis] * amplitude

    real = map_axis(0)
    imag = map_axis(1)

    normalization = np.float32(
        np.sqrt(3.0 / (2.0 * (order - 1)))
    )

    symbols = np.empty(
        len(grouped),
        dtype=np.complex64
    )

    symbols.real = real * normalization
    symbols.imag = imag * normalization

    return symbols


class QAMOpenCL:
    """
    OpenCL implementation of square Gray-coded QAM.

    Supports modulation orders 4, 16, 64 and 256.
    """

    def __init__(self, order: int, ctx=None):

        if order not in (4, 16, 64, 256):
            raise ValueError("Unsupported QAM order")

        self.order = order

        self.bits_per_symbol = (
            order.bit_length() - 1
        )

        self.normalization = np.float32(
            np.sqrt(3.0 / (2.0 * (order - 1)))
        )

        self.ctx = (
            ctx if ctx is not None
            else cl.create_some_context(interactive=False)
        )

        self.queue = cl.CommandQueue(
            self.ctx,
            properties=(
                cl.command_queue_properties.PROFILING_ENABLE
            )
        )

        path = (
            Path(__file__).resolve().parent.parent
            / "kernels"
            / "qam.cl"
        )

        self.program = cl.Program(
            self.ctx,
            path.read_text()
        ).build()

        self.kernel = cl.Kernel(
            self.program,
            "qam_modulate"
        )

    def modulate(
        self,
        bits: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """
        Modulate binary input using OpenCL.

        Parameters
        ----------
        bits : np.ndarray
            One-dimensional binary input array.

        Returns
        -------
        symbols : np.ndarray
            Complex64 modulation symbols.
        kernel_time : float
            OpenCL kernel execution time in seconds.
        """

        bits = validate_bits(
            bits,
            self.bits_per_symbol
        )

        num_symbols = (
            bits.size // self.bits_per_symbol
        )

        symbols = np.empty(
            num_symbols,
            dtype=np.complex64
        )

        mf = cl.mem_flags

        bits_buf = cl.Buffer(
            self.ctx,
            mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=bits
        )

        symbols_buf = cl.Buffer(
            self.ctx,
            mf.WRITE_ONLY,
            symbols.nbytes
        )

        event = self.kernel(
            self.queue,
            (num_symbols,),
            None,
            bits_buf,
            symbols_buf,
            np.uint32(num_symbols),
            np.uint32(self.bits_per_symbol),
            self.normalization
        )

        cl.enqueue_copy(
            self.queue,
            symbols,
            symbols_buf
        ).wait()

        kernel_time = (
            event.profile.end - event.profile.start
        ) / 1e9

        return symbols, kernel_time