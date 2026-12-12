import numpy as np


def sinusoid(
    frequency,
    sample_rate,
    duration,
    amplitude=1.0,
    phase=0.0
):
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate

    signal = amplitude * np.sin(
        2 * np.pi * frequency * t + phase
    )

    return t, signal