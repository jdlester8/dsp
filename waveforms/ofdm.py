import numpy as np

from transforms.fft import FFTOpenCL


class OFDM:
    """
    Orthogonal Frequency Division Multiplexing (OFDM).

    Supports CPU and OpenCL FFT/IFFT processing,
    subcarrier mapping, cyclic prefix insertion,
    waveform generation and demodulation.

    Parameters
    ----------
    fft_size : int
        Number of FFT bins.
    cp_size : int
        Cyclic prefix length in samples.
    subcarrier_spacing : float
        Subcarrier spacing in Hz.
    num_subcarriers : int or None
        Number of active subcarriers.
    backend : str
        Processing backend: "cpu" or "gpu".
    """

    def __init__(
        self,
        fft_size=1024,
        cp_size=72,
        subcarrier_spacing=15_000,
        num_subcarriers=None,
        backend="cpu"
    ):
        if fft_size < 2 or fft_size & (fft_size - 1):
            raise ValueError(
                "FFT size must be a power of two"
            )

        if not 0 <= cp_size <= fft_size:
            raise ValueError("Invalid cyclic prefix size")

        if subcarrier_spacing <= 0:
            raise ValueError(
                "Subcarrier spacing must be positive"
            )

        if backend not in ("cpu", "gpu"):
            raise ValueError("Invalid backend")

        self.fft_size = fft_size
        self.cp_size = cp_size
        self.subcarrier_spacing = subcarrier_spacing
        self.backend = backend

        self.num_subcarriers = (
            fft_size - 2
            if num_subcarriers is None
            else num_subcarriers
        )

        if not 0 < self.num_subcarriers <= fft_size - 2:
            raise ValueError(
                "Invalid number of active subcarriers"
            )

        self.sample_rate = (
            fft_size * subcarrier_spacing
        )

        self.symbol_size = fft_size + cp_size

        self.active_subcarriers = (
            self._create_subcarrier_indices()
        )

        self.fft = (
            FFTOpenCL()
            if backend == "gpu"
            else None
        )

    @property
    def symbol_duration(self):
        """Useful OFDM symbol duration in seconds."""

        return self.fft_size / self.sample_rate

    @property
    def cp_duration(self):
        """Cyclic prefix duration in seconds."""

        return self.cp_size / self.sample_rate

    @property
    def total_symbol_duration(self):
        """OFDM symbol duration including cyclic prefix."""

        return self.symbol_size / self.sample_rate

    @property
    def occupied_bandwidth(self):
        """Nominal active-subcarrier bandwidth in Hz."""

        return (
            self.num_subcarriers *
            self.subcarrier_spacing
        )

    def _create_subcarrier_indices(self):
        """
        Allocate subcarriers around the DC frequency.

        DC and the Nyquist bin are left unused.
        """

        negative = self.num_subcarriers // 2
        positive = self.num_subcarriers - negative

        indices = np.concatenate([
            np.arange(-negative, 0),
            np.arange(1, positive + 1)
        ])

        return indices % self.fft_size

    def map_subcarriers(self, symbols):
        """
        Map complex modulation symbols to FFT bins.

        Returns
        -------
        grid : np.ndarray
            Frequency-domain resource grid.
        padding : int
            Number of zero-padding symbols.
        """

        symbols = np.asarray(
            symbols,
            dtype=np.complex64
        )

        if symbols.ndim != 1 or symbols.size == 0:
            raise ValueError(
                "Expected a nonempty 1D symbol array"
            )

        padding = (
            -len(symbols) % self.num_subcarriers
        )

        padded = np.pad(
            symbols,
            (0, padding)
        )

        blocks = padded.reshape(
            -1,
            self.num_subcarriers
        )

        grid = np.zeros(
            (len(blocks), self.fft_size),
            dtype=np.complex64
        )

        grid[:, self.active_subcarriers] = blocks

        return grid, padding

    def unmap_subcarriers(self, grid, padding=0):
        """Extract modulation symbols from FFT bins."""

        grid = np.asarray(grid)

        if grid.ndim != 2 or grid.shape[1] != self.fft_size:
            raise ValueError("Invalid resource grid")

        if not 0 <= padding < self.num_subcarriers:
            raise ValueError("Invalid padding")

        symbols = grid[
            :, self.active_subcarriers
        ].ravel()

        if padding:
            symbols = symbols[:-padding]

        return symbols.astype(np.complex64)

    def ifft(self, grid):
        """Convert frequency-domain symbols to time domain."""

        if self.backend == "cpu":

            return np.fft.ifft(
                grid,
                axis=-1,
                norm="ortho"
            ).astype(np.complex64)

        output = np.empty_like(
            grid,
            dtype=np.complex64
        )

        scale = np.float32(
            np.sqrt(self.fft_size)
        )

        for i, row in enumerate(grid):

            transformed, _ = self.fft.ifft(row)

            output[i] = transformed * scale

        return output

    def forward_fft(self, samples):
        """Convert time-domain samples to frequency domain."""

        if self.backend == "cpu":

            return np.fft.fft(
                samples,
                axis=-1,
                norm="ortho"
            ).astype(np.complex64)

        output = np.empty_like(
            samples,
            dtype=np.complex64
        )

        scale = np.float32(
            np.sqrt(self.fft_size)
        )

        for i, row in enumerate(samples):

            transformed, _ = self.fft.fft(row)

            output[i] = transformed / scale

        return output

    def add_cyclic_prefix(self, samples):
        """Copy the end of each symbol to its beginning."""

        if self.cp_size == 0:
            return samples

        prefix = samples[:, -self.cp_size:]

        return np.concatenate(
            (prefix, samples),
            axis=1
        )

    def remove_cyclic_prefix(self, samples):
        """Remove the cyclic prefix from each OFDM symbol."""

        return samples[:, self.cp_size:]

    def modulate(self, symbols):
        """
        Generate a time-domain OFDM waveform.

        Parameters
        ----------
        symbols : np.ndarray
            Complex modulation symbols.

        Returns
        -------
        waveform : np.ndarray
            Serialized complex time-domain samples.
        grid : np.ndarray
            Frequency-domain resource grid.
        padding : int
            Number of zero-padding symbols.
        """

        grid, padding = self.map_subcarriers(symbols)

        samples = self.ifft(grid)

        samples = self.add_cyclic_prefix(samples)

        waveform = samples.ravel()

        return waveform, grid, padding

    def demodulate(self, waveform, padding=0):
        """
        Recover complex modulation symbols.

        Assumes ideal synchronization and no channel
        distortion.

        Parameters
        ----------
        waveform : np.ndarray
            Complex time-domain OFDM waveform.
        padding : int
            Number of padding symbols to remove.

        Returns
        -------
        symbols : np.ndarray
            Recovered complex modulation symbols.
        """

        waveform = np.asarray(
            waveform,
            dtype=np.complex64
        )

        if waveform.ndim != 1 or waveform.size == 0:
            raise ValueError("Invalid waveform")

        if len(waveform) % self.symbol_size != 0:
            raise ValueError(
                "Waveform contains incomplete OFDM symbols"
            )

        samples = waveform.reshape(
            -1,
            self.symbol_size
        )

        samples = self.remove_cyclic_prefix(samples)

        grid = self.forward_fft(samples)

        return self.unmap_subcarriers(
            grid,
            padding
        )

    def time_axis(self, waveform):
        """Generate time coordinates for waveform samples."""

        return (
            np.arange(len(waveform)) /
            self.sample_rate
        )

    def frequency_axis(self):
        """Generate centered FFT frequency coordinates."""

        return np.fft.fftshift(
            np.fft.fftfreq(
                self.fft_size,
                d=1 / self.sample_rate
            )
        )

    def papr(self, waveform):
        """Calculate peak-to-average power ratio in dB."""

        power = np.abs(waveform) ** 2

        average_power = np.mean(power)

        if average_power == 0:
            raise ValueError("Waveform has zero power")

        return float(
            10 * np.log10(
                np.max(power) / average_power
            )
        )