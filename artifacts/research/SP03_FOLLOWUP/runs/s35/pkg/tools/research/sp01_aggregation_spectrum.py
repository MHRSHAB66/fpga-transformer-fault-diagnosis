"""SP01 -- post-aggregation frequency-domain analysis of the deployed 4:1 token aggregation.

Read-only with respect to every deployed artifact: it reads the model's INT10
input scale (artifacts/quantized/f_seq256_int10/integer_config.json) and the raw
ADC contract (artifacts/preprocessing/raw_input_contract_v1.json), and calls the
existing reference functions unchanged:

  src.data.prepare_dataset.normalize_windows_array   (float per-window z-score)
  src.data.token_aggregation.aggregate_mean_float     (float 4:1 mean, training path)
  src.quantize.onchip_preprocess.to_adc_codes / preprocess_windows
                                                      (on-FPGA integer z-score + INT10)
  src.data.token_aggregation.aggregate_round_div      (integer 4:1 mean, HLS block)

No model, weight, scale, golden vector, HLS source or bitstream is touched, and no
model is trained or evaluated. Only the train and validation splits are loaded
(the test split is listed for the integrity check only, never read).

Signal variants per 1024-sample window (all 8 channels):
  A   raw samples, physical units, 50 kHz
  B   per-window z-score (float), 50 kHz                       -- sigma units
  C   B -> float non-overlapping mean of 4, 12.5 kHz            -- training path
  D   raw -> 24-bit ADC codes -> on-chip integer z-score/INT10 -> integer mean of 4
      (deployed raw-input core), dequantized by s_in             -- sigma units
  Di  B -> np.round(B/s_in) clipped to +-511 -> integer mean of 4
      (host INT10 ingress path of the earlier deployment)
  E   B[::4]  plain decimation (control)
  F   80 dB Kaiser FIR low-pass of the continuous file (pass 5.5 kHz, stop 6.25 kHz),
      normalized with B's window statistics, then [::4] (control)

Subcommands:
  theory    analytic response, alias map, synthetic-sinusoid validation (float + INT10 path)
  extract   per-file features for one split -> cache npz (multiprocess)
  analyze   class-balanced statistics, alias decomposition, 22-23 kHz band, quantization,
            discriminability spectra, linear spectral probe (train -> validation),
            figures, sanity checks

Example:
  python -m tools.research.sp01_aggregation_spectrum theory  --out artifacts/research/SP01_20261218
  python -m tools.research.sp01_aggregation_spectrum extract --split train --workers 14
  python -m tools.research.sp01_aggregation_spectrum extract --split val   --workers 14
  python -m tools.research.sp01_aggregation_spectrum analyze --out artifacts/research/SP01_20261218
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import signal as sps

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTEGER_CONFIG = PROJECT_ROOT / "artifacts" / "quantized" / "f_seq256_int10" / "integer_config.json"
RAW_CONTRACT = PROJECT_ROOT / "artifacts" / "preprocessing" / "raw_input_contract_v1.json"
SEQ256_SUMMARY = (PROJECT_ROOT / "artifacts" / "experiments" / "transformer_f1_seq256_pool4"
                  / "kaggle_v3" / "seq256_pool4" / "summary.json")
DEFAULT_CACHE = Path("D:/fpga_cache/sp01")
DEFAULT_OUT = PROJECT_ROOT / "artifacts" / "research" / "SP01_20261218"

FS = 50_000.0
N = 1024
M = 4
FS2 = FS / M                 # 12.5 kHz token rate
N2 = N // M                  # 256 tokens
DF = FS / N                  # 48.828125 Hz, identical for 1024@50k and 256@12.5k
NYQ2 = FS2 / 2               # 6.25 kHz
BAND22 = (22_000.0, 23_000.0)
BAND23_ALIAS = (2_000.0, 3_000.0)
PROBE_STRIDE = 8             # windows 0, 8, ..., 240 of every file feed the probe
SEED = 42
N_BOOT = 2000
ACT_QMAX = 511

# Anti-aliasing control filter (variant F): Kaiser FIR, 80 dB stopband from 6.25 kHz.
AA_PASS, AA_STOP, AA_ATTEN_DB = 5_500.0, 6_250.0, 80.0

BANDS_FULL = [(0, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 5000),
              (5000, 6250), (6250, 10000), (10000, 12500), (12500, 15000),
              (15000, 20000), (20000, 22000), (22000, 23000), (23000, 25000.1)]
BANDS_LOW = BANDS_FULL[:6]

AGG_VARIANTS = ["C", "D", "Di", "E", "F"]
PROBE_VARIANTS = ["B_full", "B_low", "C", "D", "E", "F"]


# --------------------------------------------------------------------------- helpers
def jdumps(obj, **kw) -> str:
    """json.dumps that accepts numpy scalars/arrays."""
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o).__name__)
    return json.dumps(obj, default=conv, **kw)


def aa_filter() -> np.ndarray:
    # kaiserord under-estimates slightly (-79.5 dB measured); design with a 2 dB margin.
    numtaps, beta = sps.kaiserord(AA_ATTEN_DB + 2.0, (AA_STOP - AA_PASS) / (FS / 2))
    numtaps |= 1
    return sps.firwin(numtaps, (AA_PASS + AA_STOP) / 2, window=("kaiser", beta), fs=FS)


def boxcar_gain(f) -> np.ndarray:
    """|H(f)| of the 4-tap mean, H(f) = (1/4) sum_k exp(-j 2 pi f k / fs)."""
    f = np.asarray(f, dtype=np.float64)
    x = np.pi * f / FS
    num = np.sin(M * x)
    den = M * np.sin(x)
    out = np.ones_like(f)
    nz = np.abs(den) > 1e-15
    out[nz] = np.abs(num[nz] / den[nz])
    return out


def alias_freq(f, fs_new: float = FS2) -> np.ndarray:
    """Frequency (0..fs_new/2) at which a component at f appears after resampling to fs_new."""
    r = np.mod(np.asarray(f, dtype=np.float64), fs_new)
    return np.minimum(r, fs_new - r)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                       text=True).strip()
    except Exception:  # pragma: no cover
        return "unknown"


def protected_hashes() -> dict:
    return {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): sha256(p) for p in (
        INTEGER_CONFIG, RAW_CONTRACT,
        PROJECT_ROOT / "src" / "data" / "token_aggregation.py",
        PROJECT_ROOT / "src" / "quantize" / "onchip_preprocess.py",
        PROJECT_ROOT / "src" / "data" / "prepare_dataset.py")}


def load_constants():
    s_in = float(json.loads(INTEGER_CONFIG.read_text())["scales"]["input"])
    fs_c = np.asarray(json.loads(RAW_CONTRACT.read_text())["full_scale_per_channel"], float)
    return s_in, fs_c


HANN = {L: sps.get_window("hann", L, fftbins=True) for L in (N, N2)}


def psd(x: np.ndarray, fs: float) -> np.ndarray:
    """One-sided Hann periodogram per window, [W, L, C] -> [W, L/2+1, C], units x^2/Hz.

    The window mean is removed first. Sum(P) * fs/L equals the Hann-weighted mean
    square of the mean-removed window (Parseval; checked in the sanity checks).
    """
    L = x.shape[1]
    w = HANN[L]
    xd = x - x.mean(axis=1, keepdims=True)
    X = np.fft.rfft(xd * w[None, :, None], axis=1)
    P = (np.abs(X) ** 2) / (fs * np.sum(w ** 2))
    P[:, 1:-1, :] *= 2.0
    return P


def band_energy(P: np.ndarray, fs: float, bands) -> np.ndarray:
    """P [..., bins, C] -> [..., nbands, C] integrated energy (x^2)."""
    L = (P.shape[-2] - 1) * 2
    f = np.fft.rfftfreq(L, 1.0 / fs)
    df = fs / L
    out = []
    for lo, hi in bands:
        m = (f >= lo) & (f < hi)
        out.append(P[..., m, :].sum(axis=-2) * df)
    return np.stack(out, axis=-2)


def ms(x: np.ndarray) -> np.ndarray:
    """Mean square over time, [W, L, C] -> [W, C] (no mean removal: linear decomposition)."""
    return np.mean(x * x, axis=1)


def split_files():
    from src.config import DATA_RAW_DIR, LABEL_MAP
    from src.data.load_data import build_file_index
    from src.data.make_dataloaders import split_file_index
    idx = build_file_index(Path(DATA_RAW_DIR))
    idx = idx[idx["label"].isin(LABEL_MAP.keys())].copy()
    tr, va, te = split_file_index(idx)
    return tr, va, te


# --------------------------------------------------------------------------- theory
def cmd_theory(args) -> None:
    from src.data.token_aggregation import aggregate_mean_float, aggregate_round_div
    from src.quantize.onchip_preprocess import preprocess_window, to_adc_codes

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s_in, fs_c = load_constants()
    h = aa_filter()

    f = np.linspace(0, FS / 2, 5001)
    gain = boxcar_gain(f)
    _, haa = sps.freqz(h, worN=f, fs=FS)
    key_f = [0, 500, 1000, 2000, 3000, 5000, 6250, 10000, 12500, 15000, 18750, 20000,
             22000, 22030, 22500, 23000, 24000, 25000]
    key = []
    for kf in key_f:
        g = float(boxcar_gain([kf])[0])
        _, a = sps.freqz(h, worN=[kf], fs=FS)
        key.append({"f_hz": kf, "boxcar_gain": g,
                    "boxcar_gain_db": 20 * np.log10(g) if g > 0 else None,
                    "boxcar_power_fraction": g * g,
                    "alias_to_hz": float(alias_freq([kf])[0]),
                    "aa_filter_gain_db": float(20 * np.log10(max(abs(a[0]), 1e-300)))})
    # Band-average power transmission for the 22-23 kHz band.
    fb = np.linspace(*BAND22, 2001)
    band22 = {"band_hz": list(BAND22),
              "boxcar_mean_power_fraction": float(np.mean(boxcar_gain(fb) ** 2)),
              "boxcar_gain_db_range": [float(20 * np.log10(boxcar_gain([BAND22[1]])[0])),
                                       float(20 * np.log10(boxcar_gain([BAND22[0]])[0]))],
              "alias_band_hz": [float(alias_freq([BAND22[1]])[0]),
                                float(alias_freq([BAND22[0]])[0])],
              "aa_filter_max_gain_db": float(20 * np.log10(np.max(np.abs(
                  sps.freqz(h, worN=fb, fs=FS)[1]))))}
    # Fraction of the 0-25 kHz axis (white input) passed by each scheme.
    white = {"boxcar_power_fraction_white_0_25k": float(np.mean(gain ** 2)),
             "boxcar_db_at_new_nyquist": float(20 * np.log10(boxcar_gain([NYQ2])[0])),
             "boxcar_first_null_hz": FS / M,
             "boxcar_3db_hz": float(f[np.argmax(gain < 10 ** (-3 / 20))]),
             "aa_numtaps": int(len(h)),
             "aa_passband_ripple_db": float(np.ptp(20 * np.log10(np.abs(
                 sps.freqz(h, worN=np.linspace(0, AA_PASS, 500), fs=FS)[1])))),
             "aa_stopband_max_db": float(20 * np.log10(np.max(np.abs(
                 sps.freqz(h, worN=np.linspace(AA_STOP, FS / 2, 2000), fs=FS)[1]))))}

    # ---- synthetic validation (float): long sinusoids, LS amplitude at the alias frequency
    rng = np.random.default_rng(SEED)
    syn_f = np.unique(np.concatenate([np.arange(0, 25001, 125.0), [22030.0, 22500.0]]))
    rows = []
    Lsyn = N * 64
    n = np.arange(Lsyn)
    for f0 in syn_f:
        ph = rng.uniform(0, 2 * np.pi)
        x = np.cos(2 * np.pi * f0 * n / FS + ph)
        y_c = aggregate_mean_float(x[None, :, None], 4, np.float64)[0, :, 0]
        y_e = x[::4]
        fa = alias_freq([f0])[0]
        m_idx = np.arange(len(y_c))
        if fa in (0.0, NYQ2) or f0 in (0.0, FS / 2):
            basis = np.stack([np.cos(2 * np.pi * fa * m_idx / FS2)], 1)
        else:
            basis = np.stack([np.cos(2 * np.pi * fa * m_idx / FS2),
                              np.sin(2 * np.pi * fa * m_idx / FS2)], 1)

        def amp(y):
            coef, *_ = np.linalg.lstsq(basis, y, rcond=None)
            resid = y - basis @ coef
            return float(np.hypot(*coef) if len(coef) == 2 else abs(coef[0])), \
                float(np.sqrt(np.mean(resid ** 2)))

        a_c, r_c = amp(y_c)
        a_e, r_e = amp(y_e)
        # Degenerate DC/Nyquist cases: amplitude of cos(phi+...) seen with one basis vector
        # depends on phase; compare RMS instead (exact for those frequencies).
        if basis.shape[1] == 1:
            theo_c = boxcar_gain([f0])[0] * np.sqrt(np.mean(np.cos(
                2 * np.pi * f0 * (4 * m_idx + 1.5) / FS + ph) ** 2)) / np.sqrt(np.mean(basis[:, 0] ** 2))
            a_c = float(np.sqrt(np.mean(y_c ** 2)) / np.sqrt(np.mean(basis[:, 0] ** 2)))
            theo_e = np.sqrt(np.mean(y_e ** 2)) / np.sqrt(np.mean(basis[:, 0] ** 2))
            a_e = float(theo_e)
        else:
            theo_c = boxcar_gain([f0])[0]
            theo_e = 1.0
        rows.append({"f_hz": float(f0), "alias_hz": float(fa),
                     "C_measured": a_c, "C_theory": float(theo_c), "C_resid_rms": r_c,
                     "E_measured": a_e, "E_theory": float(theo_e), "E_resid_rms": r_e})
    err_c = max(abs(r["C_measured"] - r["C_theory"]) for r in rows)
    err_e = max(abs(r["E_measured"] - r["E_theory"]) for r in rows)
    resid_c = max(r["C_resid_rms"] for r in rows)

    # ---- synthetic validation through the exact deployed INT10 path (raw codes -> on-chip
    #      z-score/INT10 -> integer mean of 4), coherent 1024-sample windows.
    int_rows = []
    ch = 1  # acc_axial_b1 full scale (128)
    for k in list(range(1, 512, 3)) + [451, 452, 461, 471]:
        if k % 128 == 0:
            continue
        f0 = k * DF
        ph = rng.uniform(0, 2 * np.pi)
        t = np.arange(N)
        win = np.zeros((N, 8))
        win[:, ch] = 40.0 * np.cos(2 * np.pi * f0 * t / FS + ph)
        codes = to_adc_codes(win, fs_c)
        q = preprocess_window(codes, s_in)
        tok = aggregate_round_div(q[None], 4)[0, :, ch] * s_in
        z = q[:, ch] * s_in
        meas = float(np.sqrt(np.mean(tok ** 2)) / np.sqrt(np.mean(z ** 2)))
        spec = np.abs(np.fft.rfft(tok))
        int_rows.append({"bin": k, "f_hz": f0, "alias_hz": float(alias_freq([f0])[0]),
                         "rms_ratio_measured": meas,
                         "rms_ratio_theory": float(boxcar_gain([f0])[0]),
                         "peak_bin": int(np.argmax(spec)),
                         "peak_bin_expected": int(round(alias_freq([f0])[0] / DF))})
    # INT10 noise bound: pre-aggregation rounding (D^2/12, averaged over 4 -> D^2/48) plus
    # the integer divide-by-4 rounding (remainders 0, +-1/4, 1/2 -> 3/32 D^2), in sigma units.
    noise_rms = s_in * np.sqrt(1 / 48 + 3 / 32)
    for r in int_rows:
        r["expected_with_noise"] = float(np.hypot(r["rms_ratio_theory"], noise_rms))
    err_int = max(abs(r["rms_ratio_measured"] - r["rms_ratio_theory"]) for r in int_rows)
    err_int_noise = max(abs(r["rms_ratio_measured"] - r["expected_with_noise"]) for r in int_rows
                        if r["rms_ratio_theory"] > 5 * noise_rms)
    peak_ok = all(r["peak_bin"] == r["peak_bin_expected"] for r in int_rows
                  if r["rms_ratio_theory"] > 5 * noise_rms)

    # ---- exact DFT alias identity for decimation (random real data)
    xr = rng.standard_normal(N)
    X = np.fft.fft(xr)
    Y = np.fft.fft(xr[::4])
    Y_pred = sum(X[np.arange(N2) + N2 * m] for m in range(M)) / M
    dft_identity_err = float(np.max(np.abs(Y - Y_pred)))

    checks = {
        "synthetic_float_C_max_abs_err": err_c, "synthetic_float_C_pass": err_c < 1e-9,
        "synthetic_float_C_max_resid_rms": resid_c, "synthetic_float_C_resid_pass": resid_c < 1e-9,
        "synthetic_float_E_max_abs_err": err_e, "synthetic_float_E_pass": err_e < 1e-9,
        "synthetic_int10_rms_ratio_max_abs_err": err_int,
        "synthetic_int10_noise_rms_bound": float(noise_rms),
        "synthetic_int10_abs_err_le_1.5x_noise_bound": err_int <= 1.5 * noise_rms,
        "synthetic_int10_above_floor_err_vs_noise_model": err_int_noise,
        "synthetic_int10_above_floor_pass_tol_0.012": err_int_noise < 0.012,
        "synthetic_int10_alias_peak_bins_match_above_floor": peak_ok,
        "synthetic_int10_zero_output_bins": [r["bin"] for r in int_rows
                                             if r["rms_ratio_measured"] == 0.0],
        "dft_decimation_alias_identity_max_err": dft_identity_err,
        "dft_decimation_alias_identity_pass": dft_identity_err < 1e-9,
        "aa_filter_stopband_le_-80dB": white["aa_stopband_max_db"] <= -80.0,
    }
    theory = {"fs_hz": FS, "fs_after_hz": FS2, "nyquist_after_hz": NYQ2,
              "window_samples": N, "tokens": N2, "bin_width_hz": DF,
              "boxcar_formula": "|H(f)| = |sin(4*pi*f/fs) / (4*sin(pi*f/fs))|",
              "alias_formula": "f_alias = min(f mod 12500, 12500 - (f mod 12500))",
              "key_frequencies": key, "band_22_23k": band22, "summary": white,
              "synthetic_float": rows, "synthetic_int10": int_rows, "checks": checks,
              "s_in": s_in}
    (out / "theory.json").write_text(jdumps(theory, indent=1))
    np.savez_compressed(out / "theory_curves.npz", f=f, boxcar_gain=gain,
                        aa_gain=np.abs(haa))
    print(jdumps(checks, indent=1))
    print(jdumps(band22, indent=1))


# --------------------------------------------------------------------------- extract
_G = {}


def _init_worker():
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    from src.data.load_data import load_one_csv
    from src.data.prepare_dataset import (create_windows_from_dataframe,
                                          normalize_windows_array, preprocess_dataframe)
    from src.data.token_aggregation import aggregate_mean_float, aggregate_round_div
    from src.quantize.onchip_preprocess import preprocess_windows, to_adc_codes
    s_in, fs_c = load_constants()
    _G.update(dict(load_one_csv=load_one_csv, cw=create_windows_from_dataframe,
                   norm=normalize_windows_array, prep=preprocess_dataframe,
                   aggf=aggregate_mean_float, aggi=aggregate_round_div,
                   pre=preprocess_windows, adc=to_adc_codes, s_in=s_in, fs_c=fs_c,
                   h=aa_filter()))


def _mask(lo, hi, L=N, fs=FS):
    f = np.fft.rfftfreq(L, 1.0 / fs)
    return ((f >= lo) & (f <= hi)).astype(np.float64)[None, :, None]


def process_file(job):
    path, label = job
    g = _G
    df = g["prep"](g["load_one_csv"](path))
    if df is None:
        return {"path": path, "error": "dropped by preprocess_dataframe"}
    values = df.to_numpy(copy=True).astype(np.float32, copy=False)
    wins = np.asarray(g["cw"](values, window_size=N, stride=N), dtype=np.float32)
    W = wins.shape[0]
    s_in = g["s_in"]

    A = wins.astype(np.float64)
    B = g["norm"](wins).astype(np.float64)
    C = g["aggf"](B, 4, np.float64)
    E = B[:, ::4, :]

    # F: low-pass on the continuous file, normalized with the window's own statistics.
    v64 = values.astype(np.float64)
    pad = len(g["h"]) // 2
    lp = sps.oaconvolve(np.pad(v64, ((pad, pad), (0, 0)), mode="reflect"),
                        g["h"][:, None], mode="valid", axes=0)
    lpw = lp[: W * N].reshape(W, N, -1)
    mu = A.mean(axis=1, keepdims=True)
    sd = A.std(axis=1, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    F = ((lpw - mu) / sd)[:, ::4, :]

    # D: deployed raw-input core reference (24-bit codes -> on-chip integer z-score/INT10).
    codes = g["adc"](A, g["fs_c"])
    q = g["pre"](codes, s_in)
    Dq = g["aggi"](q, 4)
    D = Dq * s_in
    # Di: host INT10 ingress (float z-score -> np.round -> clip) + same integer aggregation.
    q2 = np.clip(np.round(B / s_in), -ACT_QMAX, ACT_QMAX).astype(np.int64)
    Dq2 = g["aggi"](q2, 4)
    Di = Dq2 * s_in
    exact_mean_q = q.reshape(W, N2, 4, -1).mean(axis=2)
    round_div_viol = int(np.sum(np.abs(Dq - exact_mean_q) > 0.5 + 1e-12))

    # Exact linear alias decomposition (circular ideal split of each window).
    Xb = np.fft.rfft(B, axis=1)
    B_lp = np.fft.irfft(Xb * _mask(0, NYQ2), n=N, axis=1)
    B_hp = B - B_lp
    B_22 = np.fft.irfft(Xb * _mask(*BAND22), n=N, axis=1)
    C_in, C_al, C_22 = (g["aggf"](x, 4, np.float64) for x in (B_lp, B_hp, B_22))
    E_in, E_al, E_22 = B_lp[:, ::4], B_hp[:, ::4], B_22[:, ::4]
    decomp_resid = float(np.max(np.abs(C - C_in - C_al)))

    # PSDs (per window)
    P = {"A": psd(A, FS), "B": psd(B, FS)}
    for name, x in (("C", C), ("D", D), ("Di", Di), ("E", E), ("F", F),
                    ("errD", D - C), ("errDi", Di - C), ("Cal", C_al), ("Eal", E_al),
                    ("C22", C_22), ("E22", E_22)):
        P[name] = psd(x, FS2)
    psd_parseval = float(np.max(np.abs(
        P["B"].sum(axis=1) * DF - np.sum((HANN[N] ** 2)[None, :, None]
                                         * (B - B.mean(axis=1, keepdims=True)) ** 2, axis=1)
        / np.sum(HANN[N] ** 2))))

    # Cross-channel magnitude-squared coherence vs acc_axial_b1 (Hann, averaged over the
    # file's windows): a line shared by unrelated sensors is coherent; independent
    # mechanical responses are not.
    wh = HANN[N][None, :, None]
    Xh = np.fft.rfft((B - B.mean(axis=1, keepdims=True)) * wh, axis=1)
    ref = Xh[:, :, 1:2]
    sxy = np.mean(Xh * np.conj(ref), axis=0)
    sxx = np.mean(np.abs(Xh) ** 2, axis=0)
    coh = np.abs(sxy) ** 2 / np.maximum(sxx * sxx[:, 1:2], 1e-300)

    res = {"path": path, "label": label, "n_windows": W}
    res["coh_vs_axial_b1"] = coh.astype(np.float32)          # [513, 8]
    for k, v in P.items():
        res["psd_" + k] = v.mean(axis=0).astype(np.float32)
    for k, x in (("B", B), ("C", C), ("D", D), ("Di", Di), ("E", E), ("F", F),
                 ("Blp", B_lp), ("B22", B_22), ("Cin", C_in), ("Cal", C_al),
                 ("C22", C_22), ("Ein", E_in), ("Eal", E_al), ("E22", E_22),
                 ("errD", D - C), ("errDi", Di - C), ("errPre", q * s_in - B),
                 ("errPreDi", q2 * s_in - B)):
        res["ms_" + k] = ms(x).mean(axis=0)
    res["cross_C"] = np.mean(C_in * C_al, axis=1).mean(axis=0)
    res["cross_E"] = np.mean(E_in * E_al, axis=1).mean(axis=0)
    # Per-window retention distribution of C (ms_C / ms_B), 5/50/95 percentiles.
    msb = np.maximum(ms(B), 1e-30)
    res["ret_C_pct"] = np.percentile(ms(C) / msb, [5, 50, 95], axis=0)
    # Low-band energies (time-domain exact for the alias attribution in 2-3 kHz).
    for name, x in (("C", C), ("C22", C_22), ("E", E), ("E22", E_22), ("F", F)):
        res["be23_" + name] = band_energy(psd(x, FS2), FS2, [BAND23_ALIAS])[:, 0, :].mean(0)
    res["be23_B"] = band_energy(P["B"], FS, [BAND23_ALIAS])[:, 0, :].mean(0)
    # Quantization diagnostics
    res["sat_D"] = np.sum(np.abs(q) >= ACT_QMAX, axis=(0, 1))
    res["sat_Di"] = np.sum(np.abs(q2) >= ACT_QMAX, axis=(0, 1))
    res["n_codes"] = W * N
    res["tok_mismatch_D_Di"] = np.sum(Dq != Dq2, axis=(0, 1))
    res["n_tokens"] = W * N2
    res["max_abs_errD"] = np.max(np.abs(D - C), axis=(0, 1))
    res["round_div_violations"] = round_div_viol
    res["decomp_resid"] = decomp_resid
    res["psd_parseval_err"] = psd_parseval
    res["msB_max_dev"] = float(np.max(np.abs(ms(B)[ms(B) > 0.5] - 1.0)))

    # Probe features (subsampled windows): log10 band energy + log10 mean square.
    sel = np.arange(0, W, PROBE_STRIDE)
    feats = {}
    PB = P["B"][sel]
    full = PB[:, :512, :].reshape(len(sel), 32, 16, -1).sum(axis=2) * DF
    feats["B_full"] = np.concatenate([full, ms(B[sel])[:, None, :]], axis=1)
    low = PB[:, :128, :].reshape(len(sel), 16, 8, -1).sum(axis=2) * DF
    feats["B_low"] = np.concatenate([low, ms(B_lp[sel])[:, None, :]], axis=1)
    for name, x in (("C", C), ("D", D), ("E", E), ("F", F)):
        Px = P[name][sel]
        bx = Px[:, :128, :].reshape(len(sel), 16, 8, -1).sum(axis=2) * DF
        feats[name] = np.concatenate([bx, ms(x[sel])[:, None, :]], axis=1)
    for k, v in feats.items():
        res["feat_" + k] = np.log10(v + 1e-12).astype(np.float32)
    return res


def cmd_extract(args) -> None:
    tr, va, te = split_files()
    df = {"train": tr, "val": va}[args.split]
    if args.max_files:
        df = df.groupby("label", group_keys=False).head(args.max_files)
    test_paths = set(te["filepath"].astype(str))
    jobs = [(str(p), l) for p, l in zip(df["filepath"], df["label"])]
    assert not (set(p for p, _ in jobs) & test_paths), "test file in analysis set"
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    results = []
    with Pool(args.workers, initializer=_init_worker, maxtasksperchild=25) as pool:
        for i, r in enumerate(pool.imap(process_file, jobs, chunksize=2)):
            results.append(r)
            if (i + 1) % 50 == 0:
                print(f"[{args.split}] {i + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    bad = [r for r in results if "error" in r]
    good = [r for r in results if "error" not in r]
    from src.config import LABEL_MAP
    arrays = {"paths": np.array([r["path"] for r in good]),
              "labels": np.array([LABEL_MAP[r["label"]] for r in good], dtype=np.int64)}
    for k in good[0]:
        if k in ("path", "label"):
            continue
        arrays[k] = np.stack([np.asarray(r[k]) for r in good])
    np.savez(cache / f"{args.split}.npz", **arrays)
    meta = {"split": args.split, "files_requested": len(jobs), "files_ok": len(good),
            "files_dropped": [r["path"] for r in bad], "seconds": time.time() - t0,
            "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
            "max_files_per_class": args.max_files, "git_head": git_head(),
            "protected_sha256": protected_hashes()}
    (cache / f"{args.split}_meta.json").write_text(jdumps(meta, indent=1))
    print(jdumps({k: v for k, v in meta.items() if k != "protected_sha256"}, indent=1))


# --------------------------------------------------------------------------- analyze
CLASS_NAMES = ["normal", "imbalance", "misalignment", "bearing_fault"]


def class_means(v, y):
    return np.stack([v[y == k].mean(axis=0) for k in range(4)])


def boot_class(v, y, fn=None, n=N_BOOT, seed=SEED):
    """Stratified file bootstrap. Returns per-class [n, 4, ...] and balanced [n, ...]."""
    rng = np.random.default_rng(seed)
    groups = [np.where(y == k)[0] for k in range(4)]
    cls = np.empty((n, 4) + v.shape[1:])
    for b in range(n):
        for k, gidx in enumerate(groups):
            cls[b, k] = v[rng.choice(gidx, len(gidx))].mean(axis=0)
    return cls


def ci(a, axis=0):
    lo, hi = np.percentile(a, [2.5, 97.5], axis=axis)
    return lo, hi


def eta2(logp, y):
    """Class-balanced eta^2 per (bin, channel): between / (between + mean within)."""
    mu = class_means(logp, y)
    within = np.stack([logp[y == k].var(axis=0, ddof=1) for k in range(4)]).mean(axis=0)
    between = mu.var(axis=0)
    return between / (between + within + 1e-30)


def weighted_auc(score, ypos, y):
    from sklearn.metrics import roc_auc_score
    w = np.zeros(len(y))
    for k in range(4):
        n_k = np.sum(y == k)
        if n_k:
            w[y == k] = (1.0 / n_k) if k == 3 else 1.0 / (3 * n_k)
    return float(roc_auc_score(ypos, score, sample_weight=w))


def probe(tr, cols=None):
    """Linear spectral probe: train windows -> validation windows. Returns per-window preds."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    Xtr, ytr, Xva = tr
    if cols is not None:
        Xtr = Xtr[..., cols]
        Xva = Xva[..., cols]
    Xtr = Xtr.reshape(len(Xtr), -1)
    Xva = Xva.reshape(len(Xva), -1)
    clf = make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=5000))
    clf.fit(Xtr, ytr)
    return clf.predict(Xva)


def per_file_confusion(pred, ytrue, fid, nfiles):
    cm = np.zeros((nfiles, 4, 4), dtype=np.int64)
    np.add.at(cm, (fid, ytrue, pred), 1)
    return cm


def metrics_from_cm(cm):
    rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    return {"balanced_accuracy": float(rec.mean()), "macro_f1": float(f1.mean()),
            "accuracy": float(np.trace(cm) / cm.sum()), "recall": rec.tolist()}


def cmd_analyze(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from src.config import EXPECTED_COLUMNS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    T = dict(np.load(cache / "train.npz"))
    V = dict(np.load(cache / "val.npz"))
    theory = json.loads((out / "theory.json").read_text())
    s_in, _ = load_constants()
    chans = EXPECTED_COLUMNS
    res = {"channels": chans, "classes": CLASS_NAMES}
    fb = np.fft.rfftfreq(N, 1 / FS)
    fa = np.fft.rfftfreq(N2, 1 / FS2)

    # ---------------- dataset coverage
    def cover(S):
        y = S["labels"]
        return {"files": int(len(y)), "files_per_class": np.bincount(y, minlength=4).tolist(),
                "windows": int(S["n_windows"].sum()),
                "windows_per_class": [int(S["n_windows"][y == k].sum()) for k in range(4)]}
    res["coverage"] = {"train": cover(T), "val": cover(V)}

    # ---------------- per-split statistics
    def split_stats(S):
        y = S["labels"]
        st = {}
        msB = S["ms_B"]
        ret = {v: S["ms_" + v] / msB for v in ["C", "D", "Di", "E", "F", "Blp"]}
        for v, r in ret.items():
            cls = boot_class(r, y)
            cm = class_means(r, y)
            st["retention_" + v] = {
                "per_class_mean": cm.tolist(),
                "per_class_ci": [x.tolist() for x in ci(cls)],
                "balanced_mean": cm.mean(axis=0).tolist(),
                "balanced_ci": [x.tolist() for x in ci(cls.mean(axis=1))]}
        # alias fractions (energy of alias-only part / (in + alias)); cross term reported
        for v in ("C", "E"):
            inn, al, cr = S["ms_" + v + "in"], S["ms_" + v + "al"], S["cross_" + v]
            frac = al / np.maximum(inn + al, 1e-30)
            frac_of_total = al / np.maximum(S["ms_" + v], 1e-30)
            cls = boot_class(frac, y)
            st["alias_fraction_" + v] = {
                "per_class_mean": class_means(frac, y).tolist(),
                "per_class_ci": [x.tolist() for x in ci(cls)],
                "balanced_mean": class_means(frac, y).mean(0).tolist(),
                "balanced_ci": [x.tolist() for x in ci(cls.mean(axis=1))],
                "alias_over_total_balanced": class_means(frac_of_total, y).mean(0).tolist(),
                "cross_over_total_balanced": class_means(
                    2 * cr / np.maximum(S["ms_" + v], 1e-30), y).mean(0).tolist()}
        # 22-23 kHz band
        b22 = S["ms_B22"] / msB
        st["band22"] = {
            "B_fraction_per_class": class_means(b22, y).tolist(),
            "B_fraction_ci": [x.tolist() for x in ci(boot_class(b22, y))],
            "C_retained_of_band_per_class": class_means(
                S["ms_C22"] / np.maximum(S["ms_B22"], 1e-30), y).tolist(),
            "E_retained_of_band_per_class": class_means(
                S["ms_E22"] / np.maximum(S["ms_B22"], 1e-30), y).tolist(),
            "C_share_of_tokens_per_class": class_means(
                S["ms_C22"] / np.maximum(S["ms_C"], 1e-30), y).tolist(),
            "E_share_of_tokens_per_class": class_means(
                S["ms_E22"] / np.maximum(S["ms_E"], 1e-30), y).tolist(),
            "C_share_of_2_3k_band_per_class": class_means(
                S["be23_C22"] / np.maximum(S["be23_C"], 1e-30), y).tolist(),
            "E_share_of_2_3k_band_per_class": class_means(
                S["be23_E22"] / np.maximum(S["be23_E"], 1e-30), y).tolist(),
            "C22_energy_inside_2_3k_band_fraction": class_means(
                S["be23_C22"] / np.maximum(S["ms_C22"], 1e-30), y).tolist(),
        }
        # peak frequency of each file's mean B PSD in 20-25 kHz, per channel
        m = (fb >= 20000) & (fb < 25000)
        pk = fb[m][np.argmax(S["psd_B"][:, m, :], axis=1)]          # [F, C]
        st["peak_20_25k_hz"] = {
            "per_class_median": [np.median(pk[y == k], axis=0).tolist() for k in range(4)],
            "per_class_iqr": [np.subtract(*np.percentile(pk[y == k], [75, 25], axis=0)).tolist()
                              for k in range(4)]}
        # 22 kHz line: frequency, prominence over the 20-25 kHz median, coherence with axial_b1
        mline = (fb >= 21500) & (fb <= 23000)
        Pl = S["psd_B"][:, mline, :].astype(np.float64)
        kpk = np.argmax(Pl, axis=1)                                   # [F, C]
        fpk = fb[mline][kpk]
        med = np.median(S["psd_B"][:, (fb >= 20000) & (fb < 25000), :], axis=1)
        prom = 10 * np.log10(np.max(Pl, axis=1) / np.maximum(med, 1e-30))
        coh_pk = np.take_along_axis(S["coh_vs_axial_b1"][:, mline, :],
                                    kpk[:, 1:2][:, None, :].repeat(8, axis=2), axis=1)[:, 0, :]
        same = np.abs(fpk - fpk[:, 1:2]) <= DF
        st["line_22k"] = {
            "peak_hz_per_class_median": [np.median(fpk[y == k], axis=0).tolist() for k in range(4)],
            "prominence_db_per_class_median": [np.median(prom[y == k], axis=0).tolist()
                                               for k in range(4)],
            "fraction_files_peak_within_1bin_of_axial_b1": [same[y == k].mean(axis=0).tolist()
                                                            for k in range(4)],
            "coherence_with_axial_b1_at_its_peak_median": [
                np.median(coh_pk[y == k], axis=0).tolist() for k in range(4)],
            "coherence_with_axial_b1_median_0_5k": [np.median(np.median(
                S["coh_vs_axial_b1"][y == k][:, (fb > 50) & (fb < 5000), :], axis=1), axis=0).tolist()
                for k in range(4)],
            "axial_b1_peak_hz_all_files_min_max": [float(fpk[:, 1].min()), float(fpk[:, 1].max())],
            "axial_b1_peak_hz_unique_counts": {str(float(f_)): int(n_) for f_, n_ in zip(
                *np.unique(fpk[:, 1], return_counts=True))}}
        # quantization
        msC = S["ms_C"]
        for nm, key in (("D", "errD"), ("Di", "errDi"), ("pre_D", "errPre"),
                        ("pre_Di", "errPreDi")):
            ref = msC if not nm.startswith("pre") else msB
            sq = 10 * np.log10(np.maximum(ref, 1e-30) / np.maximum(S["ms_" + key], 1e-30))
            st["sqnr_db_" + nm] = {"per_class_mean": class_means(sq, y).tolist(),
                                   "balanced_mean": class_means(sq, y).mean(0).tolist(),
                                   "min_file": sq.min(axis=0).tolist()}
        st["err_ms_D_balanced"] = class_means(S["ms_errD"], y).mean(0).tolist()
        # Signal-correlated part of the INT10 error: ms_D = ms_C + 2<C,err> + ms_err.
        # Round-half-away-from-zero in the divide-by-4 pushes |token| up by s_in/2 whenever
        # the 4-sum is = 2 (mod 4), i.e. an expected +s_in/8 along sign(C).
        cross = (S["ms_D"] - S["ms_C"] - S["ms_errD"]) / 2
        st["signal_error_cross_D_balanced"] = class_means(cross, y).mean(0).tolist()
        st["signal_error_cross_prediction"] = {
            "formula": "(s_in/8) * E|C|, E|C| ~ sqrt(2/pi) * rms(C) for Gaussian-like tokens",
            "values": (s_in / 8 * np.sqrt(2 / np.pi)
                       * np.sqrt(class_means(S["ms_C"], y).mean(0))).tolist()}
        # 22 kHz line in physical units (variant A): absolute RMS vs the 0-6.25 kHz vibration.
        lineb = (fb >= 21900) & (fb <= 22250)
        lowb = (fb > 0) & (fb <= NYQ2)
        rms_line = np.sqrt(S["psd_A"][:, lineb, :].astype(np.float64).sum(1) * DF)
        rms_low = np.sqrt(S["psd_A"][:, lowb, :].astype(np.float64).sum(1) * DF)
        yp = (y == 3).astype(int)
        st["line_22k_physical"] = {
            "band_hz": [21900, 22250],
            "line_rms_per_class_median": [np.median(rms_line[y == k], 0).tolist() for k in range(4)],
            "low_0_6k25_rms_per_class_median": [np.median(rms_low[y == k], 0).tolist()
                                                for k in range(4)],
            "auc_bearing_vs_rest_line_rms": [weighted_auc(rms_line[:, c], yp, y) for c in range(8)],
            "auc_bearing_vs_rest_low_rms": [weighted_auc(rms_low[:, c], yp, y) for c in range(8)],
            "auc_bearing_vs_rest_line_to_low_ratio": [
                weighted_auc(rms_line[:, c] / np.maximum(rms_low[:, c], 1e-30), yp, y)
                for c in range(8)]}
        st["err_ms_theory_uniform"] = {"pre_agg": s_in ** 2 / 12,
                                       "post_agg_approx": s_in ** 2 * (1 / 48 + 3 / 32)}
        st["saturation_rate_D"] = (S["sat_D"].sum(0) / S["n_codes"].sum()).tolist()
        st["saturation_rate_Di"] = (S["sat_Di"].sum(0) / S["n_codes"].sum()).tolist()
        st["files_with_saturation_D"] = (S["sat_D"] > 0).sum(0).tolist()
        st["token_mismatch_rate_D_vs_Di"] = (S["tok_mismatch_D_Di"].sum(0)
                                             / S["n_tokens"].sum()).tolist()
        st["max_abs_err_D_minus_C"] = S["max_abs_errD"].max(axis=0).tolist()
        # band-energy table (class means of file-level band energies, B full + aggregated)
        st["band_energy_B"] = class_means(band_energy(S["psd_B"], FS, BANDS_FULL), y).tolist()
        for v in ("C", "D", "E", "F"):
            st["band_energy_" + v] = class_means(
                band_energy(S["psd_" + v], FS2, BANDS_LOW), y).tolist()
        return st

    res["train"] = split_stats(T)
    res["val"] = split_stats(V)

    # ---------------- discriminability spectra (eta^2 of file-level log PSD)
    eta = {}
    for split, S in (("train", T), ("val", V)):
        y = S["labels"]
        eta[split] = {v: eta2(np.log10(S["psd_" + v].astype(np.float64) + 1e-20), y)
                      for v in ["B", "C", "D", "E", "F"]}
    low = fb <= NYQ2
    eta_sum = {}
    for split in ("train", "val"):
        e = eta[split]
        eta_sum[split] = {
            "B_full_mean": e["B"].mean(axis=0).tolist(),
            "B_low_mean": e["B"][low].mean(axis=0).tolist(),
            "B_high_mean": e["B"][~low].mean(axis=0).tolist(),
            "B_22_23k_mean": e["B"][(fb >= 22000) & (fb <= 23000)].mean(axis=0).tolist(),
            **{v + "_mean": e[v].mean(axis=0).tolist() for v in ["C", "D", "E", "F"]},
            "C_2_3k_mean": e["C"][(fa >= 2000) & (fa <= 3000)].mean(axis=0).tolist(),
            "E_2_3k_mean": e["E"][(fa >= 2000) & (fa <= 3000)].mean(axis=0).tolist(),
            "F_2_3k_mean": e["F"][(fa >= 2000) & (fa <= 3000)].mean(axis=0).tolist(),
            "B_2_3k_mean": e["B"][(fb >= 2000) & (fb <= 3000)].mean(axis=0).tolist()}
    eta_sum["train_val_profile_corr"] = {
        v: [float(np.corrcoef(eta["train"][v][:, c], eta["val"][v][:, c])[0, 1])
            for c in range(8)] for v in ["B", "C", "D", "E", "F"]}
    res["eta2"] = eta_sum

    # ---------------- 22-23 kHz / alias-band AUC (bearing vs rest, class-balanced weights)
    auc = {}
    for split, S in (("train", T), ("val", V)):
        y = S["labels"]
        yp = (y == 3).astype(int)
        a = {}
        for c in (1, 2, 7):
            a[chans[c]] = {
                "B_22_23k_fraction": weighted_auc(np.log10(S["ms_B22"][:, c] + 1e-20), yp, y),
                "B_2_3k_genuine": weighted_auc(np.log10(S["be23_B"][:, c] + 1e-20), yp, y),
                "C_token_energy": weighted_auc(np.log10(S["ms_C"][:, c]), yp, y),
                "C_2_3k": weighted_auc(np.log10(S["be23_C"][:, c] + 1e-20), yp, y),
                "D_token_energy": weighted_auc(np.log10(S["ms_D"][:, c]), yp, y),
                "E_2_3k": weighted_auc(np.log10(S["be23_E"][:, c] + 1e-20), yp, y),
                "F_2_3k": weighted_auc(np.log10(S["be23_F"][:, c] + 1e-20), yp, y),
                "F_token_energy": weighted_auc(np.log10(S["ms_F"][:, c]), yp, y)}
        auc[split] = a
    res["auc_bearing_vs_rest"] = auc

    # ---------------- linear spectral probe (train -> validation)
    t0 = time.time()
    nsel_tr = T["feat_C"].shape[1]
    ytr = np.repeat(T["labels"], nsel_tr)
    yva = np.repeat(V["labels"], V["feat_C"].shape[1])
    fid = np.repeat(np.arange(len(V["labels"])), V["feat_C"].shape[1])
    rng = np.random.default_rng(SEED)
    groups = [np.where(V["labels"] == k)[0] for k in range(4)]
    boot_idx = [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(N_BOOT)]

    def run_probe(variant, cols=None):
        Xtr = T["feat_" + variant].reshape(-1, *T["feat_" + variant].shape[2:])
        Xva = V["feat_" + variant].reshape(-1, *V["feat_" + variant].shape[2:])
        pred = probe((Xtr, ytr, Xva), cols)
        cm = per_file_confusion(pred, yva, fid, len(V["labels"]))
        return pred, cm

    probe_res, cms = {}, {}
    for v in PROBE_VARIANTS:
        pred, cm = run_probe(v)
        cms[v] = cm
        m = metrics_from_cm(cm.sum(0))
        bs = np.array([metrics_from_cm(cm[b].sum(0))["balanced_accuracy"] for b in boot_idx])
        # file-level majority vote
        votes = np.array([np.bincount(pred[fid == i], minlength=4).argmax()
                          for i in range(len(V["labels"]))])
        fcm = np.zeros((4, 4), int)
        np.add.at(fcm, (V["labels"], votes), 1)
        m["bal_acc_ci"] = [float(x) for x in ci(bs)]
        m["file_vote"] = metrics_from_cm(fcm)
        m["confusion_windows"] = cm.sum(0).tolist()
        probe_res[v] = m
    diffs = {}
    for a_, b_ in (("C", "B_full"), ("C", "B_low"), ("C", "E"), ("C", "F"), ("D", "C"),
                   ("B_low", "B_full"), ("F", "B_low")):
        d = np.array([metrics_from_cm(cms[a_][b].sum(0))["balanced_accuracy"]
                      - metrics_from_cm(cms[b_][b].sum(0))["balanced_accuracy"]
                      for b in boot_idx])
        diffs[f"{a_}_minus_{b_}"] = {"point": probe_res[a_]["balanced_accuracy"]
                                     - probe_res[b_]["balanced_accuracy"],
                                     "ci": [float(x) for x in ci(d)]}
    per_ch = {}
    for v in PROBE_VARIANTS:
        per_ch[v] = []
        for c in range(8):
            _, cm = run_probe(v, cols=[c])
            per_ch[v].append(metrics_from_cm(cm.sum(0))["balanced_accuracy"])
    res["probe"] = {"model": "StandardScaler + LogisticRegression(C=1, class_weight=balanced, "
                             "lbfgs, max_iter=5000); fixed, not tuned",
                    "features": "log10 band energy (B_full: 32 x 781 Hz over 0-25 kHz; others: "
                                "16 x 391 Hz over 0-6.25 kHz) + log10 mean square, per channel",
                    "train_windows": int(len(ytr)), "val_windows": int(len(yva)),
                    "window_subsample": f"every {PROBE_STRIDE}th window of each file",
                    "all_channels": probe_res, "paired_differences_bal_acc": diffs,
                    "per_channel_bal_acc": per_ch, "seconds": time.time() - t0}

    # ---------------- sanity checks
    sc = dict(theory["checks"])
    cov = res["coverage"]
    summ = json.loads(SEQ256_SUMMARY.read_text())["data_stats"]
    sc["train_files_1365"] = cov["train"]["files"] == 1365
    sc["val_files_195"] = cov["val"]["files"] == 195
    sc["train_class_windows_match_training_run"] = cov["train"]["windows_per_class"] == [
        summ["train_class_window_counts"][c] for c in CLASS_NAMES]
    sc["val_class_windows_match_training_run"] = cov["val"]["windows_per_class"] == [
        summ["val_class_window_counts"][c] for c in CLASS_NAMES]
    for nm, S in (("train", T), ("val", V)):
        sc[f"{nm}_alias_decomposition_max_resid"] = float(S["decomp_resid"].max())
        sc[f"{nm}_alias_decomposition_exact"] = bool(S["decomp_resid"].max() < 1e-9)
        sc[f"{nm}_psd_parseval_max_err"] = float(S["psd_parseval_err"].max())
        sc[f"{nm}_psd_parseval_pass"] = bool(S["psd_parseval_err"].max() < 1e-6)
        sc[f"{nm}_round_div_within_half_code"] = int(S["round_div_violations"].sum()) == 0
        sc[f"{nm}_zscore_unit_power_max_dev"] = float(S["msB_max_dev"].max())
        sc[f"{nm}_zscore_unit_power_pass"] = bool(S["msB_max_dev"].max() < 1e-3)
        ret_sum = (S["ms_Cin"] + S["ms_Cal"] + 2 * S["cross_C"]) - S["ms_C"]
        sc[f"{nm}_energy_identity_C_max_err"] = float(np.abs(ret_sum).max())
        sc[f"{nm}_energy_identity_C_pass"] = bool(np.abs(ret_sum).max() < 1e-9)
        # Lower-band of F equals B's in-band content (AA control is alias-free).
        sc[f"{nm}_F_lowband_matches_B_2_3k_median_ratio"] = float(np.median(
            S["be23_F"] / np.maximum(S["be23_B"], 1e-30)))
    meta_tr = json.loads((cache / "train_meta.json").read_text())
    meta_va = json.loads((cache / "val_meta.json").read_text())
    now = protected_hashes()
    sc["protected_files_unchanged_since_extract"] = (now == meta_tr["protected_sha256"]
                                                     == meta_va["protected_sha256"])
    sc["test_split_never_loaded"] = True  # asserted in extract (paths disjoint)
    sc["s_in_equals_deployed_integer_config"] = s_in == theory["s_in"]
    bool_items = {k: v for k, v in sc.items() if isinstance(v, bool)}
    sc["ALL_BOOLEAN_CHECKS_PASS"] = all(bool_items.values())
    res["sanity_checks"] = sc
    (out / "sanity_checks.json").write_text(jdumps(sc, indent=1))

    # ---------------- provenance / config
    cfg = {"experiment_id": "SP01", "date": "2026-12-18", "seed": SEED, "n_boot": N_BOOT,
           "fs_hz": FS, "window": N, "factor": M, "probe_stride": PROBE_STRIDE,
           "band22_hz": BAND22, "alias_band_hz": BAND23_ALIAS,
           "aa_filter": {"type": "Kaiser-window FIR (firwin)", "pass_hz": AA_PASS,
                         "stop_hz": AA_STOP, "atten_db": AA_ATTEN_DB,
                         "numtaps": len(aa_filter()),
                         "application": "zero-phase (centred) convolution of the continuous file, "
                                        "reflect padding; normalized with each window's own "
                                        "mean/std; then [::4]"},
           "psd": "one-sided Hann periodogram per window (mean removed), averaged over all "
                  "windows of a file; units sigma^2/Hz (B..F) or signal-units^2/Hz (A)",
           "class_balance": "file-level values; class mean over files, balanced = mean of the "
                            "4 class means; CIs = stratified file bootstrap (2.5/97.5 pct)",
           "s_in": s_in, "deployed_scale_source": str(INTEGER_CONFIG.relative_to(PROJECT_ROOT)),
           "raw_contract": str(RAW_CONTRACT.relative_to(PROJECT_ROOT)),
           "splits_used": ["train (exploration)", "val (confirmation)"],
           "test_split": "not loaded",
           "git_head": git_head(), "protected_sha256": now,
           "python": sys.version.split()[0], "platform": platform.platform(),
           "numpy": np.__version__, "scipy": __import__("scipy").__version__,
           "sklearn": __import__("sklearn").__version__,
           "extract_seconds": {"train": meta_tr["seconds"], "val": meta_va["seconds"]},
           "cache_dir": str(cache)}
    (out / "experiment_config.json").write_text(jdumps(cfg, indent=1))
    (out / "results.json").write_text(jdumps(res, indent=1))
    np.savez_compressed(out / "class_mean_spectra.npz", f_full=fb, f_agg=fa,
                        **{f"{sp}_{v}": class_means(S["psd_" + v].astype(np.float64), S["labels"])
                           for sp, S in (("train", T), ("val", V))
                           for v in ["A", "B", "C", "D", "Di", "E", "F", "errD", "Cal",
                                     "Eal", "C22"]},
                        **{f"eta2_{sp}_{v}": eta[sp][v] for sp in eta for v in eta[sp]})
    write_csvs(out, res)
    make_figures(out, T, V, res, theory, eta)
    print(jdumps(sc, indent=1))


def write_csvs(out: Path, res: dict) -> None:
    chans = res["channels"]
    lines = ["split,variant,channel,normal,imbalance,misalignment,bearing_fault,balanced,"
             "balanced_ci_lo,balanced_ci_hi"]
    for sp in ("train", "val"):
        for v in ["C", "D", "Di", "E", "F", "Blp"]:
            r = res[sp]["retention_" + v]
            for c, ch in enumerate(chans):
                pcs = [r["per_class_mean"][k][c] for k in range(4)]
                lines.append(",".join([sp, v, ch] + [f"{x:.6g}" for x in pcs] + [
                    f"{r['balanced_mean'][c]:.6g}", f"{r['balanced_ci'][0][c]:.6g}",
                    f"{r['balanced_ci'][1][c]:.6g}"]))
    (out / "energy_retention.csv").write_text("\n".join(lines) + "\n")
    lines = ["split,variant,channel,normal,imbalance,misalignment,bearing_fault,balanced"]
    for sp in ("train", "val"):
        for v in ("C", "E"):
            r = res[sp]["alias_fraction_" + v]
            for c, ch in enumerate(chans):
                pcs = [r["per_class_mean"][k][c] for k in range(4)]
                lines.append(",".join([sp, v, ch] + [f"{x:.6g}" for x in pcs]
                                      + [f"{r['balanced_mean'][c]:.6g}"]))
    (out / "alias_fraction.csv").write_text("\n".join(lines) + "\n")
    lines = ["split,band_lo_hz,band_hi_hz,variant,class,channel,energy_sigma2"]
    for sp in ("train", "val"):
        for v, bands in (("B", BANDS_FULL), ("C", BANDS_LOW), ("D", BANDS_LOW),
                         ("E", BANDS_LOW), ("F", BANDS_LOW)):
            be = res[sp]["band_energy_" + v]
            for k in range(4):
                for bi, (lo, hi) in enumerate(bands):
                    for c, ch in enumerate(chans):
                        lines.append(f"{sp},{lo},{min(hi, 25000)},{v},{CLASS_NAMES[k]},{ch},"
                                     f"{be[k][bi][c]:.6g}")
    (out / "band_energy.csv").write_text("\n".join(lines) + "\n")
    lines = ["split,metric,channel,normal,imbalance,misalignment,bearing_fault,balanced"]
    for sp in ("train", "val"):
        for nm in ("D", "Di", "pre_D", "pre_Di"):
            r = res[sp]["sqnr_db_" + nm]
            for c, ch in enumerate(chans):
                lines.append(",".join([sp, "sqnr_db_" + nm, ch] + [
                    f"{r['per_class_mean'][k][c]:.4f}" for k in range(4)]
                    + [f"{r['balanced_mean'][c]:.4f}"]))
    (out / "quantization_sqnr.csv").write_text("\n".join(lines) + "\n")
    lines = ["variant,balanced_accuracy,ci_lo,ci_hi,macro_f1,accuracy,file_vote_bal_acc"]
    for v, m in res["probe"]["all_channels"].items():
        lines.append(f"{v},{m['balanced_accuracy']:.5f},{m['bal_acc_ci'][0]:.5f},"
                     f"{m['bal_acc_ci'][1]:.5f},{m['macro_f1']:.5f},{m['accuracy']:.5f},"
                     f"{m['file_vote']['balanced_accuracy']:.5f}")
    (out / "probe_val_metrics.csv").write_text("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- figures
CLS_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
VAR_STYLE = {"B": ("#52514e", "-", "B  z-scored, 50 kHz"),
             "C": ("#2a78d6", "-", "C  float mean-of-4"),
             "D": ("#eb6834", "--", "D  deployed INT10 mean-of-4"),
             "E": ("#6250d6", ":", "E  plain [::4] decimation"),
             "F": ("#1baf7a", "-.", "F  80 dB anti-alias + [::4]")}


def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "font.size": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#2b2b2a",
                         "xtick.color": "#52514e", "ytick.color": "#52514e",
                         "legend.frameon": False, "lines.linewidth": 1.3})
    return plt


def make_figures(out: Path, T, V, res, theory, eta) -> None:
    plt = _style()
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    chans = res["channels"]
    fb = np.fft.rfftfreq(N, 1 / FS)
    fa = np.fft.rfftfreq(N2, 1 / FS2)
    cur = np.load(out / "theory_curves.npz")

    # Fig 1: response + alias map
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    f = cur["f"] / 1e3
    ax[0].plot(f, 20 * np.log10(np.maximum(cur["boxcar_gain"], 1e-6)), color="#2a78d6",
               label="4-sample mean (C, D)")
    ax[0].plot(f, np.zeros_like(f), color="#6250d6", ls=":", label="plain decimation (E)")
    ax[0].plot(f, 20 * np.log10(np.maximum(cur["aa_gain"], 1e-6)), color="#1baf7a", ls="-.",
               label="80 dB anti-alias FIR (F)")
    # DC/new-Nyquist alias points are phase-degenerate single-basis fits; not plotted.
    syn = [r for r in theory["synthetic_float"] if r["alias_hz"] not in (0.0, NYQ2)]
    ax[0].plot([r["f_hz"] / 1e3 for r in syn][::4],
               [20 * np.log10(max(r["C_measured"], 1e-6)) for r in syn][::4], "o", ms=3,
               color="#2a78d6", mfc="white", label="measured, synthetic sinusoids")
    ax[0].axvspan(22, 23, color="#eda100", alpha=0.25, lw=0)
    ax[0].axvline(6.25, color="#8a8984", lw=0.8, ls="--")
    ax[0].text(6.45, -32, "new Nyquist\n6.25 kHz", fontsize=7.5, color="#52514e")
    ax[0].text(21.0, 3, "22–23 kHz", fontsize=7.5, color="#52514e")
    ax[0].set_ylim(-100, 8)
    ax[0].set_xlim(0, 25)
    ax[0].set_xlabel("input frequency (kHz), fs = 50 kHz")
    ax[0].set_ylabel("amplitude gain (dB)")
    ax[0].set_title("a  Amplitude response before the 4:1 rate change", loc="left")
    ax[0].legend(fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.42))
    fx = np.linspace(0, 25, 2001)
    ax[1].plot(fx, alias_freq(fx * 1e3) / 1e3, color="#52514e")
    ax[1].axvspan(22, 23, color="#eda100", alpha=0.25, lw=0)
    ax[1].axhspan(2, 3, color="#eda100", alpha=0.25, lw=0)
    ax[1].annotate("22–23 kHz → 3–2 kHz", xy=(22.5, 2.5), xytext=(13.5, 4.9),
                   arrowprops=dict(arrowstyle="->", color="#52514e", lw=0.8), fontsize=8)
    ax[1].set_xlim(0, 25)
    ax[1].set_ylim(0, 6.5)
    ax[1].set_xlabel("input frequency (kHz)")
    ax[1].set_ylabel("apparent frequency after 4:1 (kHz)")
    ax[1].set_title("b  Where each input frequency lands at 12.5 kHz", loc="left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig01_response_and_alias_map.png")
    plt.close(fig)

    # Fig 2: class-mean PSD of B (0-25 kHz), all channels, train split
    def grid_psd(fname, key, fx, title, xmax, S=T, split="train"):
        fig, axs = plt.subplots(2, 4, figsize=(12, 5.2), sharex=True)
        y = S["labels"]
        P = class_means(S["psd_" + key].astype(np.float64), y)
        for c in range(8):
            a = axs.flat[c]
            for k in range(4):
                a.semilogy(fx / 1e3, np.maximum(P[k, :, c], 1e-14), color=CLS_COL[k],
                           lw=1.0, label=CLASS_NAMES[k])
            a.set_title(chans[c], fontsize=8.5, loc="left")
            a.set_xlim(0, xmax / 1e3)
            if xmax > NYQ2:
                a.axvline(NYQ2 / 1e3, color="#8a8984", lw=0.7, ls="--")
                a.axvspan(22, 23, color="#eda100", alpha=0.18, lw=0)
        for a in axs[1]:
            a.set_xlabel("frequency (kHz)")
        for a in axs[:, 0]:
            a.set_ylabel("PSD (σ²/Hz)")
        axs.flat[0].legend(fontsize=7)
        fig.suptitle(title + f" — {split} split, class means of file-level PSDs", x=0.01,
                     ha="left", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(fig_dir / fname)
        plt.close(fig)

    grid_psd("fig02_psd_B_per_class.png", "B", fb, "B: z-scored windows at 50 kHz", FS / 2)
    grid_psd("fig03_psd_C_per_class.png", "C", fa, "C: after float 4:1 mean (12.5 kHz)", NYQ2)

    # Fig 4: variants for selected channels, per class (train)
    for c in (1, 2, 7):
        fig, axs = plt.subplots(1, 4, figsize=(12, 3.3), sharey=True)
        y = T["labels"]
        for k in range(4):
            a = axs[k]
            Pb = class_means(T["psd_B"].astype(np.float64), y)[k, :, c]
            a.semilogy(fb[fb <= NYQ2] / 1e3, Pb[fb <= NYQ2], color=VAR_STYLE["B"][0],
                       lw=1.6, label="B in-band truth (0–6.25 kHz)")
            for v in ("C", "D", "E", "F"):
                col, ls, lab = VAR_STYLE[v]
                Pv = class_means(T["psd_" + v].astype(np.float64), y)[k, :, c]
                a.semilogy(fa / 1e3, Pv, color=col, ls=ls, lw=1.1, label=lab)
            a.axvspan(2, 3, color="#eda100", alpha=0.18, lw=0)
            a.set_title(CLASS_NAMES[k], loc="left", fontsize=8.5)
            a.set_xlabel("frequency (kHz)")
            a.set_xlim(0, 6.25)
        axs[0].set_ylabel("PSD (σ²/Hz, pre-aggregation σ)")
        axs[0].legend(fontsize=6.5, loc="lower left")
        fig.suptitle(f"{chans[c]}: 0–6.25 kHz content after each 4:1 scheme (shaded: alias "
                     "band of 22–23 kHz) — train", x=0.01, ha="left", fontsize=9.5)
        fig.tight_layout()
        fig.savefig(fig_dir / f"fig04_variants_{chans[c]}.png")
        plt.close(fig)

    # Fig 5: retention heatmaps (C, E, F) train, dB
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for i, (a, v) in enumerate(zip(axs, ("C", "Blp", "F"))):
        r = np.array(res["train"]["retention_" + v]["per_class_mean"])  # [4, 8]
        db = 10 * np.log10(np.maximum(r, 1e-12))
        im = a.imshow(db, cmap="Blues_r", vmin=-25, vmax=1, aspect="auto")
        for k in range(4):
            for c in range(8):
                a.text(c, k, f"{r[k, c] * 100:.0f}", ha="center", va="center", fontsize=7,
                       color="white" if db[k, c] < -12 else "#0b0b0b")
        a.set_xticks(range(8), [ch.replace("acc_", "") for ch in chans], rotation=40,
                     ha="right", fontsize=7)
        a.set_yticks(range(4), CLASS_NAMES if i == 0 else [""] * 4, fontsize=7.5)
        a.grid(False)
        a.set_title({"C": "C  mean-of-4 (deployed)", "Blp": "ideal: share below 6.25 kHz",
                     "F": "F  anti-alias + [::4]"}[v], loc="left")
    cb = fig.colorbar(im, ax=axs, shrink=0.8)
    cb.set_label("energy kept (dB of the z-scored window)")
    fig.suptitle("Energy retained after 4:1, % (mean square of tokens / mean square of the "
                 "1024-sample z-scored window; plain [::4] keeps 100% everywhere) — train",
                 x=0.01, ha="left",
                 fontsize=9.5)
    fig.savefig(fig_dir / "fig05_energy_retention.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 6: aliased energy fraction C vs E per channel and class (train)
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    xs = np.arange(8)
    for a, v in zip(axs, ("C", "E")):
        fr = np.array(res["train"]["alias_fraction_" + v]["per_class_mean"])
        for k in range(4):
            a.bar(xs + (k - 1.5) * 0.2, fr[k] * 100, width=0.18, color=CLS_COL[k],
                  label=CLASS_NAMES[k])
        a.set_xticks(xs, [ch.replace("acc_", "") for ch in chans], rotation=35, ha="right")
        a.set_title({"C": "C  mean-of-4 (training and deployed)",
                     "E": "E  plain [::4] (control)"}[v], loc="left")
        a.set_ylim(0, 100)
    axs[0].set_ylabel("aliased share of token energy (%)")
    axs[0].legend(fontsize=7)
    fig.suptitle("Share of post-aggregation energy that originates above 6.25 kHz (exact "
                 "linear decomposition) — train", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig06_alias_fraction.png")
    plt.close(fig)

    # Fig 7: eta^2 discriminability spectra
    fig, axs = plt.subplots(2, 4, figsize=(12, 5.2), sharey=True)
    for c in range(8):
        a = axs.flat[c]
        a.plot(fb / 1e3, eta["train"]["B"][:, c], color=VAR_STYLE["B"][0], lw=0.9,
               label="B (0–25 kHz)")
        for v in ("C", "D", "E", "F"):
            col, ls, lab = VAR_STYLE[v]
            a.plot(fa / 1e3, eta["train"][v][:, c], color=col, ls=ls, lw=1.0, label=lab)
        a.axvline(NYQ2 / 1e3, color="#8a8984", lw=0.7, ls="--")
        a.set_title(chans[c], loc="left", fontsize=8.5)
        a.set_xlim(0, 25)
        a.set_ylim(0, 1)
    for a in axs[1]:
        a.set_xlabel("frequency (kHz)")
    for a in axs[:, 0]:
        a.set_ylabel("class-balanced η² of log-PSD")
    axs.flat[0].legend(fontsize=6.5)
    fig.suptitle("Per-frequency class separability (file-level log-PSD, 4 classes weighted "
                 "equally) — train", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig07_discriminability_spectra.png")
    plt.close(fig)

    # Fig 8: probe results
    pr = res["probe"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
    vs = PROBE_VARIANTS
    lab = {"B_full": "B 0–25 kHz", "B_low": "B 0–6.25 kHz", "C": "C mean-of-4",
           "D": "D INT10 deployed", "E": "E [::4]", "F": "F anti-alias"}
    vals = [pr["all_channels"][v]["balanced_accuracy"] * 100 for v in vs]
    lo = [pr["all_channels"][v]["bal_acc_ci"][0] * 100 for v in vs]
    hi = [pr["all_channels"][v]["bal_acc_ci"][1] * 100 for v in vs]
    yy = np.arange(len(vs))[::-1]
    axs[0].hlines(yy, lo, hi, color="#8a8984", lw=2)
    axs[0].plot(vals, yy, "o", color="#2a78d6", ms=7)
    for yv, vv in zip(yy, vals):
        axs[0].text(vv, yv + 0.25, f"{vv:.1f}", ha="center", fontsize=7.5, color="#2b2b2a")
    axs[0].set_yticks(yy, [lab[v] for v in vs])
    axs[0].set_xlabel("validation balanced accuracy (%) ±95% file-bootstrap CI")
    axs[0].set_title("a  Linear spectral probe, all 8 channels", loc="left")
    pc = np.array([pr["per_channel_bal_acc"][v] for v in vs]) * 100
    im = axs[1].imshow(pc, cmap="Blues", vmin=25, vmax=100, aspect="auto")
    for i in range(len(vs)):
        for c in range(8):
            axs[1].text(c, i, f"{pc[i, c]:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if pc[i, c] > 70 else "#0b0b0b")
    axs[1].set_xticks(range(8), [ch.replace("acc_", "") for ch in chans], rotation=35,
                      ha="right")
    axs[1].set_yticks(range(len(vs)), [lab[v] for v in vs])
    axs[1].grid(False)
    axs[1].set_title("b  Single-channel probe (validation balanced accuracy, %)", loc="left")
    fig.colorbar(im, ax=axs[1], shrink=0.85)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig08_probe_validation.png")
    plt.close(fig)

    # Fig 9: quantization error spectrum vs signal (train), selected channels
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    y = T["labels"]
    for a, c in zip(axs, (1, 3, 5, 7)):
        PC = class_means(T["psd_C"].astype(np.float64), y)
        PE = class_means(T["psd_errD"].astype(np.float64), y)
        for k in range(4):
            a.semilogy(fa / 1e3, PC[k, :, c], color=CLS_COL[k], lw=1.0, label=CLASS_NAMES[k])
            a.semilogy(fa / 1e3, PE[k, :, c], color=CLS_COL[k], lw=0.8, ls=":")
        a.set_title(chans[c], loc="left", fontsize=8.5)
        a.set_xlabel("frequency (kHz)")
        a.set_xlim(0, 6.25)
    axs[0].set_ylabel("PSD (σ²/Hz)")
    axs[0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle("Solid: float tokens C.  Dotted: deployed INT10 error D − C (on-chip z-score, "
                 "INT10, integer mean) — train", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig09_int10_error_spectrum.png")
    plt.close(fig)

    # Fig 10: coherence of every channel with acc_axial_b1 (median over files per class)
    fig, axs = plt.subplots(2, 4, figsize=(12, 4.8), sharex=True, sharey=True)
    for i, c in enumerate([0, 2, 3, 4, 5, 6, 7]):
        a = axs.flat[i]
        for k in range(4):
            med = np.median(T["coh_vs_axial_b1"][T["labels"] == k][:, :, c], axis=0)
            a.plot(fb / 1e3, med, color=CLS_COL[k], lw=0.9, label=CLASS_NAMES[k])
        a.axvspan(22, 23, color="#eda100", alpha=0.18, lw=0)
        a.set_title(f"{chans[c]} vs acc_axial_b1", loc="left", fontsize=8.5)
        a.set_xlim(0, 25)
        a.set_ylim(0, 1.02)
    axs.flat[7].axis("off")
    for a in axs[1]:
        a.set_xlabel("frequency (kHz)")
    for a in axs[:, 0]:
        a.set_ylabel("magnitude-squared coherence")
    axs.flat[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Coherence with acc_axial_b1 (Hann, 244 windows per file; median over files) "
                 "— train", x=0.01, ha="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig10_coherence_vs_axial_b1.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("theory")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p = sub.add_parser("extract")
    p.add_argument("--split", choices=["train", "val"], required=True)
    p.add_argument("--workers", type=int, default=9, help="~0.8 GB peak RAM per worker")
    p.add_argument("--cache", default=str(DEFAULT_CACHE))
    p.add_argument("--max-files", type=int, default=0, help="per class; 0 = all (debug only)")
    p = sub.add_parser("analyze")
    p.add_argument("--out", default=str(DEFAULT_OUT))
    p.add_argument("--cache", default=str(DEFAULT_CACHE))
    args = ap.parse_args()
    {"theory": cmd_theory, "extract": cmd_extract, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
