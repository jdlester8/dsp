from pathlib import Path

import numpy as np
import pyopencl as cl


class FFTOpenCL:

    def __init__(self):
        self.ctx = cl.create_some_context(
            interactive=False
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
            / "fft.cl"
        )

        self.program = cl.Program(
            self.ctx,
            path.read_text()
        ).build()

        self.bit_reverse = cl.Kernel(
            self.program, "bit_reverse"
        )

        self.fft_stage = cl.Kernel(
            self.program, "fft_stage"
        )

        self.normalize = cl.Kernel(
            self.program, "normalize"
        )

    def transform(self, signal, inverse=False):

        signal = np.ascontiguousarray(
            signal,
            dtype=np.complex64
        )

        if signal.ndim != 1:
            raise ValueError("Expected a 1D signal")

        n = len(signal)

        if n == 0 or (n & (n - 1)) != 0:
            raise ValueError(
                "Signal length must be a power of two"
            )

        log_n = n.bit_length() - 1

        output = np.empty_like(signal)

        mf = cl.mem_flags

        input_buf = cl.Buffer(
            self.ctx,
            mf.READ_ONLY | mf.COPY_HOST_PTR,
            hostbuf=signal
        )

        data_buf = cl.Buffer(
            self.ctx,
            mf.READ_WRITE,
            signal.nbytes
        )

        events = []

        # Bit reversal
        event = self.bit_reverse(
            self.queue,
            (n,),
            None,
            input_buf,
            data_buf,
            np.uint32(n),
            np.uint32(log_n)
        )

        events.append(event)

        # Execute FFT stages
        for stage in range(1, log_n + 1):

            event = self.fft_stage(
                self.queue,
                (n // 2,),
                None,
                data_buf,
                np.uint32(n),
                np.uint32(stage),
                np.int32(inverse)
            )

            events.append(event)

        # IFFT normalization
        if inverse:
            event = self.normalize(
                self.queue,
                (n,),
                None,
                data_buf,
                np.uint32(n)
            )

            events.append(event)

        # Copy results to host
        cl.enqueue_copy(
            self.queue,
            output,
            data_buf
        ).wait()

        # Total kernel execution time
        kernel_time = sum(
            event.profile.end - event.profile.start
            for event in events
        ) / 1e9

        return output, kernel_time

    def fft(self, signal):
        """
        computes the forward Fast-Fourier Transform

        Notes
        -----
        Uses the radix-2 Cooley-Tukey algorithm.

        Parameters
        -----
        signal: np.ndarray

        Returns
        -----
        list of 2-tuple, 32-bit floating-point, complex numbers

        Example
        -----

        """
        return self.transform(signal, inverse=False)

    def ifft(self, signal):
        return self.transform(signal, inverse=True)