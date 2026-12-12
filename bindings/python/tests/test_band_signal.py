"""bandSignal: the frequency-domain filter applied on read (the stored bins x the gain, one inverse transform, the chunk's own samples), against numpy"""
import numpy as np

import nxr_neuro.compute.spectral as S


def test_a_gain_of_one_gives_the_chunk_back_and_a_cosine_its_exponential():
    N, overlap, own = 64, 16, 32
    x = np.random.default_rng(0).standard_normal((3, N))
    y = S.bandSignal(np.fft.rfft(x, axis=1).T, 0, np.ones(N // 2 + 1), N, overlap, own, analytic=False)
    assert np.abs(y - x[:, overlap:overlap + own]).max() < 1e-12
    t = np.arange(N)
    C = np.fft.rfft(np.cos(2 * np.pi * 5 * t / N)[None], axis=1).T[3:8]       # the band's stored bins only
    z = S.bandSignal(C, 3, np.ones(5), N, overlap, own)
    assert np.abs(z[0] - np.exp(2j * np.pi * 5 * t[overlap:overlap + own] / N)).max() < 1e-12


def test_a_band_equals_numpy_filtering_the_whole_transform():
    N, overlap, own = 128, 32, 64
    x = np.random.default_rng(1).standard_normal((2, N))
    X = np.fft.rfft(x, axis=1)
    g = np.exp(-0.5 * ((np.arange(N // 2 + 1) - 20) / 4.0) ** 2)                # a gaussian band on bin 20
    want = np.fft.irfft(X * g, n=N, axis=1)[:, overlap:overlap + own]
    got = S.bandSignal(X.T, 0, g, N, overlap, own, analytic=False)
    assert np.abs(got - want).max() < 1e-12
    assert np.abs(S.bandSignal(X.T, 0, g, N, overlap, own).real - want).max() < 1e-12   # Re of the analytic signal is the filtered signal
