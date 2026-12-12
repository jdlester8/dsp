from pathlib import Path

import numpy as np
import pyopencl as cl
import matplotlib.pyplot as plt

def qpsk_cpu(bits):
    bits = np.asarray(bits, dtype=np.float32)

    real = 1 - 2 * bits[0::2]
    imag = 1 - 2 * bits[1::2]

    return (real + 1j * imag) * np.float32(1 / np.sqrt(2))


class QPSKOpenCL:

    def __init__(self):
        self.ctx = cl.create_some_context(interactive=False)

        self.queue = cl.CommandQueue(
            self.ctx,
            properties=cl.command_queue_properties.PROFILING_ENABLE
        )

        path = Path(__file__).resolve().parent.parent / "kernels" / "qpsk.cl"

        self.program = cl.Program(
            self.ctx,
            path.read_text()
        ).build()

        self.kernel = cl.Kernel(
            self.program,
            "qpsk_modulate"
        )

    def modulate(self, bits):
        bits = np.ascontiguousarray(bits, dtype=np.uint8)

        if bits.size == 0 or bits.size % 2 != 0:
            raise ValueError("Expected a positive, even number of bits")

        num_symbols = bits.size // 2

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
            np.uint32(num_symbols)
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