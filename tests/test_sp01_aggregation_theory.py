"""Data-free checks of the SP01 frequency analysis of the 4:1 token aggregation."""
import numpy as np

from src.data.token_aggregation import aggregate_mean_float, aggregate_round_div
from tools.research.sp01_aggregation_spectrum import (
    FS, alias_freq, aa_filter, boxcar_gain, psd)


def test_boxcar_gain_matches_aggregation_of_sinusoids():
    n = np.arange(4096)
    for f in (0.0, 1000.0, 6250.0, 10000.0, 12500.0, 22021.484375, 23000.0):
        x = np.cos(2 * np.pi * f * n / FS + 0.3)
        y = aggregate_mean_float(x[None, :, None], 4, np.float64)[0, :, 0]
        # mean of 4 samples is |H(f)| * cos(phase at the group centre)
        expect = boxcar_gain([f])[0] * np.cos(2 * np.pi * f * (4 * np.arange(1024) + 1.5) / FS + 0.3)
        assert np.max(np.abs(np.abs(y) - np.abs(expect))) < 1e-12


def test_key_gains_and_alias_locations():
    assert abs(20 * np.log10(boxcar_gain([6250.0])[0]) + 3.698) < 1e-3
    assert boxcar_gain([12500.0])[0] < 1e-12
    assert abs(20 * np.log10(boxcar_gain([22000.0])[0]) + 15.18) < 1e-2
    assert abs(20 * np.log10(boxcar_gain([23000.0])[0]) + 18.32) < 1e-2
    np.testing.assert_allclose(alias_freq([22000.0, 22500.0, 23000.0, 22021.484375]),
                               [3000.0, 2500.0, 2000.0, 2978.515625])


def test_decimation_dft_alias_identity():
    x = np.random.default_rng(0).standard_normal(1024)
    X = np.fft.fft(x)
    Y = np.fft.fft(x[::4])
    pred = sum(X[np.arange(256) + 256 * m] for m in range(4)) / 4
    assert np.max(np.abs(Y - pred)) < 1e-9


def test_antialias_control_filter_stopband():
    from scipy.signal import freqz
    _, h = freqz(aa_filter(), worN=np.linspace(6250, 25000, 4000), fs=FS)
    assert 20 * np.log10(np.max(np.abs(h))) <= -80.0


def test_psd_parseval():
    x = np.random.default_rng(1).standard_normal((3, 1024, 2))
    P = psd(x, FS)
    w = np.hanning(1025)[:-1]  # periodic Hann, as scipy get_window(fftbins=True)
    xd = x - x.mean(axis=1, keepdims=True)
    ref = np.sum(w[None, :, None] ** 2 * xd ** 2, axis=1) / np.sum(w ** 2)
    np.testing.assert_allclose(P.sum(axis=1) * FS / 1024, ref, rtol=1e-12)


def test_integer_aggregation_error_bound_and_bias():
    # Uniform codes: round-half-away division error is in [-1/2, 1/2] code and its
    # magnitude bias is +1/8 code along sign(sum) (remainder 2 of 4 rounds outward).
    rng = np.random.default_rng(2)
    q = rng.integers(-511, 512, size=(200, 1024, 1))
    tok = aggregate_round_div(q, 4)
    exact = q.reshape(200, 256, 4, 1).mean(axis=2)
    err = tok - exact
    assert np.max(np.abs(err)) <= 0.5
    nz = exact != 0
    bias = np.mean((err * np.sign(exact))[nz])
    assert abs(bias - 0.125) < 0.01
