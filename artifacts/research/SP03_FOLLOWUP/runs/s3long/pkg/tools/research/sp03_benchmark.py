"""SP03 -- Transformer necessity, robustness and efficiency benchmark (Kaggle side).

Compares the deployed SEQ=256 Transformer family with simpler models on MAFAULDA,
under one data contract, with every expensive step on Kaggle:

  cache      (Kaggle CPU) one pass over the 1,560 train+validation files (the original
             test split is never read): exact SEQ=256 tokens (float32), z-scored
             1024-sample windows (float16, for noise augmentation), per-window channel
             sigma, SP01 spectral features, and noisy validation copies at 30/20/10/5/0/-5
             dB generated with fixed seeds (identical for every model).
  gpu        (Kaggle GPU, 2 x T4) a job list of neural models (T1/T2/T3*/N1/N2), 2
             worker processes per GPU, data resident on the GPU.
  classical  (Kaggle CPU) logistic regression and histogram GBDT on amplitude /
             spectral / spectral+amplitude features for E1-E5 and E7.

Neural families
  T1  TransformerBaseline (SEQ=256, d=32, 4 heads, FFN 64, 1 layer)            9,492 params
  T2  T1 + 8 standardized ln(sigma) features concatenated to the pooled vector  9,620
  T3a T2 trained with a random COMMON gain, ln g ~ U(-ln 2, ln 2) per window
  T3b T2 trained with independent per-channel gains, ln g_c ~ U(-ln 1.5, ln 1.5)
  T3c T2 with RELATIVE features ln(sigma_c) - mean_c ln(sigma_c): invariant to a common
      multiplicative gain (not to independent per-channel gains)
  N1  1D CNN on the same tokens: 3 conv blocks (k=7,5,5; 16/32/32 ch; BN+ReLU; stride
      1/2/2) -> global average pooling -> Linear(32, 4)
  N2  MLP on the flattened tokens: 2048 -> 5 (ReLU) -> 4
  N1amp  N1 + the T2 amplitude input: the 8 standardized ln(sigma) features (same
      train-only standardizer) concatenated after global average pooling (and N1's
      dropout) -> Linear(40, 4); amplitude columns start at zero, so at initialization
      N1amp(x, z) == N1(x) for every z (the T2 convention). 8,980 params
All neural models: Adam 1e-3, batch 64, class-weighted cross-entropy (n / (4 n_k)),
at most 60 epochs, patience 12, checkpoint = best selection-set macro-F1, seed = job seed
for initialization and batch order.

Noise (V4 definition, tools/robustness_cmodel.perturb): white Gaussian noise per window
and channel with variance = window AC power / 10^(SNR/10), added to the raw signal before
the z-score. Because the z-score is affine-invariant this equals z' = zscore(z + k eps),
k = 10^(-SNR/20), on the z-scored window; sigma' = sigma * std(z + k eps). eps is drawn
per validation window from default_rng([20261218, window_index]) and shared across SNRs.

Gain: a multiplicative gain applied to the raw signal before preprocessing leaves the
z-scored tokens unchanged (up to float rounding) and multiplies sigma by g. Per-channel
draws are LOG-UNIFORM in [1/r, r] (r = 1.1, 1.25, 1.5, 2.0), i.e. the SP02 "+-s" spreads
were [1/(1+s), 1+s], not [1-s, 1+s].
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CLASSES = ["normal", "imbalance", "misalignment", "bearing_fault"]
NOISE_SEED = 20261218
SNRS = [30, 20, 10, 5, 0, -5]
WINDOW, FACTOR, SEQ, NCH = 1024, 4, 256, 8
AMP_EPS = 1e-8
EPOCHS, PATIENCE, BATCH, LR = 60, 12, 64, 1e-3
TRAIN_NOISE_P, TRAIN_NOISE_SNR = 0.5, (0.0, 30.0)      # = generalization_study random_noise
GLOBAL_GAINS = [0.5, 0.63, 0.8, 0.9, 1.0, 1.1, 1.25, 1.6, 2.0]
LOGU_RATIOS = [1.1, 1.25, 1.5, 2.0]
LOGU_DRAWS = 10
CALIBRATION = {   # fixed sensor-calibration scenarios (channel gains)
    "cal_b1_sensor_x1.2": [1, 1.2, 1.2, 1.2, 1, 1, 1, 1],
    "cal_b2_sensor_x0.8": [1, 1, 1, 1, 0.8, 0.8, 0.8, 1],
    "cal_mic_preamp_x0.5": [1, 1, 1, 1, 1, 1, 1, 0.5],
    "cal_accel_amp_x2": [1, 2, 2, 2, 2, 2, 2, 1],
}
# Pre-declared T3 selection score (gain-robust score, GRS): mean validation balanced
# accuracy over these scenarios (chosen before any T3 result was seen).
GRS_SCENARIOS = (["global_x0.8", "global_x0.9", "global_x1.0", "global_x1.1", "global_x1.25"]
                 + [f"logu_r{r}_d{k}" for r in (1.1, 1.25) for k in range(LOGU_DRAWS)]
                 + list(CALIBRATION))
COMBINED = [  # E7: noise + gain, applied to validation (pre-declared)
    ("snr10+global_x1.25", 10, [1.25] * 8), ("snr10+cal_mic_preamp_x0.5", 10, CALIBRATION[
        "cal_mic_preamp_x0.5"]), ("snr5+global_x0.8", 5, [0.8] * 8),
    ("snr5+cal_b1_sensor_x1.2", 5, CALIBRATION["cal_b1_sensor_x1.2"])]
AMP_FAMILIES = {"T2", "T3a", "T3b", "T3c", "N1amp"}

# Severity / speed hold-outs: identical tables to tools/generalization_study.py, applied
# to the 1,560 train+validation files only (the original test files are excluded).
SEV_MID = {"imbalance": ("20g", "10g"), "horizontal-misalignment": ("1.0mm", "1.5mm"),
           "vertical-misalignment": ("1.27mm", "0.63mm")}
SEV_MAX = {"imbalance": ("35g", "30g"), "horizontal-misalignment": ("2.0mm", "1.5mm"),
           "vertical-misalignment": ("1.90mm", "1.78mm")}
BEARING_MID, BEARING_MAX = ("20g", "6g"), ("35g", "20g")


def jdump(obj) -> str:
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o).__name__)
    return json.dumps(obj, default=conv, indent=1)


# =========================================================================== scenarios
def gain_scenarios():
    """[(name, kind, gains[8])], deterministic and identical for every model."""
    out = [(f"global_x{g}", "global", np.full(NCH, g)) for g in GLOBAL_GAINS]
    for r in LOGU_RATIOS:
        for k in range(LOGU_DRAWS):
            rng = np.random.default_rng([NOISE_SEED, 7, int(round(r * 100)), k])
            out.append((f"logu_r{r}_d{k}", f"logu_r{r}",
                        np.exp(rng.uniform(-np.log(r), np.log(r), NCH))))
    for c in range(NCH):
        for g in (0.5, 2.0):
            v = np.ones(NCH)
            v[c] = g
            out.append((f"single_c{c}_x{g}", "single_channel", v))
    for name, v in CALIBRATION.items():
        out.append((name, "calibration", np.asarray(v, float)))
    return out


# =========================================================================== splits
def condition_of(path):
    parts = Path(str(path).replace("\\", "/")).parts
    return "/".join(parts[parts.index("mafaulda") + 1:-1])


def gen_assign(name, cond, speed):
    """Tags 'train' / 'val' / 'test' for a generalization split (generalization_study rules)."""
    n = len(cond)
    tag = np.full(n, "train", dtype=object)
    if name == "speed_mid":
        tag[(speed >= 37) & (speed < 47)] = "test"
        tag[(speed >= 22) & (speed < 27)] = "val"
        return tag
    table = SEV_MID if name == "sev_mid" else SEV_MAX
    bearing = BEARING_MID if name == "sev_mid" else BEARING_MAX
    for i, c in enumerate(cond):
        parts = c.split("/")
        if parts[0] == "normal":
            continue
        test_lvl, val_lvl = table[parts[0]] if parts[0] in table else bearing
        if parts[-1] == test_lvl:
            tag[i] = "test"
        elif parts[-1] == val_lvl:
            tag[i] = "val"
    normal = np.where(np.asarray(cond) == "normal")[0]
    s = speed[normal]
    tag[normal[(s >= 37) & (s < 47)]] = "test"      # sev_mid and sev_max_nmid rule
    tag[normal[(s >= 22) & (s < 27)]] = "val"
    return tag


def subset_files(file_labels, frac, seed):
    """Nested, class-stratified file subset: first max(2, round(frac*n_k)) files of a
    per-class permutation fixed by seed (so 5% c 10% c 25% c 50% for one seed)."""
    keep = []
    for k in range(4):
        idx = np.where(file_labels == k)[0]
        perm = np.random.default_rng([NOISE_SEED, 3, seed, k]).permutation(idx)
        keep.extend(perm[:max(2, int(round(frac * len(idx))))].tolist())
    return np.sort(np.asarray(keep))


# =========================================================================== metrics
def metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm).astype(float)
    rec = tp / np.maximum(cm.sum(1), 1)
    prec = tp / np.maximum(cm.sum(0), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    an, af = cm[0].sum(), cm[1:].sum()
    return {"accuracy": float(tp.sum() / max(cm.sum(), 1)), "balanced_accuracy": float(rec.mean()),
            "macro_f1": float(f1.mean()), "precision": prec.tolist(), "recall": rec.tolist(),
            "f1": f1.tolist(), "normal_recall": float(rec[0]),
            "false_alarm_rate": float(cm[0, 1:].sum() / max(an, 1)),
            "fault_recall": float(cm[1:, 1:].sum() / max(af, 1)),
            "missed_fault_rate": float(cm[1:, 0].sum() / max(af, 1)),
            "confusion": cm.tolist(), "windows": int(cm.sum())}


def cm_of(pred, y):
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    return cm


SUMMARY_KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "normal_recall",
                "false_alarm_rate", "fault_recall", "missed_fault_rate"]


def short(m):
    return {k: m[k] for k in SUMMARY_KEYS + ["recall"]}


# =========================================================================== cache
def spec_features(tokens):
    """SP01 'C' spectral features of SEQ=256 tokens: log10 energy in 16 x 390.6 Hz bands
    over 0-6.25 kHz + log10 mean square, per channel -> [W, 17, 8] float32."""
    from tools.research.sp01_aggregation_spectrum import DF, FS2, psd
    C = np.asarray(tokens, dtype=np.float64)
    W = C.shape[0]
    P = psd(C, FS2)
    bands = P[:, :128, :].reshape(W, 16, 8, -1).sum(axis=2) * DF
    return np.log10(np.concatenate([bands, np.mean(C * C, axis=1)[:, None, :]], axis=1)
                    + 1e-12).astype(np.float32)


def _tokens_from_z(z):
    from src.data.prepare_dataset import normalize_windows_array
    from src.data.token_aggregation import aggregate_mean_float
    return aggregate_mean_float(normalize_windows_array(z.astype(np.float32)), FACTOR,
                                output_dtype=np.float32)


def _cache_file(job):
    from src.data.prepare_dataset import normalize_windows_array
    from tools.research.sp02_amplitude import window_arrays
    path, vstart = job
    out = window_arrays(path)
    if out is None:
        raise RuntimeError(f"file dropped by preprocessing: {path}")
    wins, sigma, tokens = out
    z = normalize_windows_array(wins)
    res = {"tok": tokens, "z": z.astype(np.float16), "sig": sigma, "spec": spec_features(tokens)}
    if vstart is not None:                                   # validation: noisy copies
        eps = np.stack([np.random.default_rng([NOISE_SEED, vstart + j]).standard_normal(
            (WINDOW, NCH), dtype=np.float32) for j in range(len(z))])
        for snr in SNRS:
            zn = z + np.float32(10 ** (-snr / 20)) * eps
            tok = _tokens_from_z(zn)
            res[f"n{snr}_tok"] = tok
            res[f"n{snr}_sig"] = (sigma.astype(np.float64)
                                  * zn.astype(np.float64).std(axis=1)).astype(np.float32)
            res[f"n{snr}_spec"] = spec_features(tok)
    return res


def _limit(df, n):
    return df if not n else df.groupby("label", group_keys=False).head(n).reset_index(drop=True)


def cmd_cache(args):
    from tools.research.sp02_amplitude import split_index
    from src.config import LABEL_MAP
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr, va, te = split_index(args.raw_dir)
    assert not set(te["filepath"]) & (set(tr["filepath"]) | set(va["filepath"]))
    tr, va = _limit(tr, args.max_files), _limit(va, args.max_files)
    files = ([(str(p), l, "train") for p, l in zip(tr["filepath"], tr["label"])]
             + [(str(p), l, "val") for p, l in zip(va["filepath"], va["label"])])
    W = 244                                                  # every MAFAULDA file: 250,000 rows
    n = {"train": sum(f[2] == "train" for f in files) * W, "val": sum(f[2] == "val" for f in files) * W}
    mm = {}

    def mk(name, shape, dtype):
        mm[name] = np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype,
                                             shape=shape)
    for s in ("train", "val"):
        mk(f"tok_{s}", (n[s], SEQ, NCH), np.float32)
        mk(f"z_{s}", (n[s], WINDOW, NCH), np.float16)
        mk(f"sig_{s}", (n[s], NCH), np.float32)
        mk(f"spec_{s}", (n[s], 17, NCH), np.float32)
    for snr in SNRS:
        mk(f"val_n{snr}_tok", (n["val"], SEQ, NCH), np.float32)
        mk(f"val_n{snr}_sig", (n["val"], NCH), np.float32)
        mk(f"val_n{snr}_spec", (n["val"], 17, NCH), np.float32)
    jobs, vpos = [], 0
    for p, _, s in files:
        jobs.append((p, vpos if s == "val" else None))
        vpos += W if s == "val" else 0
    pos = {"train": 0, "val": 0}
    meta_files = []
    with Pool(args.workers, maxtasksperchild=20) as pool:
        for i, (r, (p, l, s)) in enumerate(zip(pool.imap(_cache_file, jobs, chunksize=1), files)):
            k = len(r["tok"])
            assert k == W, (p, k)
            a = pos[s]
            for key in ("tok", "z", "sig", "spec"):
                mm[f"{key}_{s}"][a:a + k] = r[key]
            if s == "val":
                for snr in SNRS:
                    for key in ("tok", "sig", "spec"):
                        mm[f"val_n{snr}_{key}"][a:a + k] = r[f"n{snr}_{key}"]
            meta_files.append({"path": p.split("/mafaulda/", 1)[-1].replace("\\", "/"),
                               "label": LABEL_MAP[l], "split": s, "cond": condition_of(p),
                               "speed": float(Path(p).stem), "start": a, "windows": k})
            pos[s] += k
            if (i + 1) % 100 == 0:
                print(f"[cache] {i + 1}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    for v in mm.values():
        v.flush()
    meta = {"files": meta_files, "windows": n, "snrs": SNRS, "noise_seed": NOISE_SEED,
            "test_files_listed_not_loaded": len(te), "debug_max_files_per_class": args.max_files,
            "seconds": time.time() - t0,
            "contents": {"tok": "float32 [N,256,8] exact SEQ=256 tokens",
                         "z": "float16 [N,1024,8] z-scored windows",
                         "sig": "float32 [N,8] population std of the raw window",
                         "spec": "float32 [N,17,8] SP01 C features",
                         "val_n{snr}_*": "validation with V4-definition noise at SNR dB"}}
    (out / "meta.json").write_text(jdump(meta))
    print(f"[cache] done {meta['seconds']:.0f}s windows={n}", flush=True)


class Cache:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = json.loads((self.root / "meta.json").read_text())
        F = self.meta["files"]
        self.files = F
        self.file_label = np.array([f["label"] for f in F])
        self.file_split = np.array([f["split"] for f in F])
        self.file_cond = np.array([f["cond"] for f in F])
        self.file_speed = np.array([f["speed"] for f in F])
        # pool = train rows then val rows; file f occupies pool rows [off_f, off_f + 244)
        ntr = self.meta["windows"]["train"]
        self.ntr = ntr
        self.off = np.array([f["start"] + (ntr if f["split"] == "val" else 0) for f in F])
        self.nwin = np.array([f["windows"] for f in F])
        # files are stored contiguously in list order (train files, then validation files)
        assert np.array_equal(self.off, np.concatenate([[0], np.cumsum(self.nwin)[:-1]]))
        self.fid_pool = np.repeat(np.arange(len(F)), self.nwin)
        self.y_pool = self.file_label[self.fid_pool]

    def load(self, name, mmap=True):
        return np.load(self.root / f"{name}.npy", mmap_mode="r" if mmap else None)

    def rows_of_files(self, fids):
        return np.concatenate([np.arange(self.off[f], self.off[f] + self.nwin[f]) for f in fids])

    def split_files(self, split, frac=None, subset_seed=None):
        """(train_fids, select_fids, report_fids or None)."""
        tr = np.where(self.file_split == "train")[0]
        va = np.where(self.file_split == "val")[0]
        if split == "random":
            if frac and frac < 1:
                tr = tr[subset_files(self.file_label[tr], frac, subset_seed)]
            return tr, va, None
        tag = gen_assign(split, self.file_cond, self.file_speed)
        return np.where(tag == "train")[0], np.where(tag == "val")[0], np.where(tag == "test")[0]


# =========================================================================== models
def build_model(family):
    import torch
    import torch.nn as nn
    from tools.research.sp02_amplitude import MODEL_CFG, build_models
    Base, Amp = build_models()
    if family == "T1":
        return Base(**MODEL_CFG)
    if family in AMP_FAMILIES and family.startswith("T"):
        return Amp(n_amp=8, **MODEL_CFG)
    if family in ("N1", "N1amp"):
        class CNN(nn.Module):
            def __init__(self):
                super().__init__()
                def blk(ci, co, k, s):
                    return [nn.Conv1d(ci, co, k, stride=s, padding=k // 2), nn.BatchNorm1d(co),
                            nn.ReLU()]
                self.f = nn.Sequential(*blk(8, 16, 7, 1), *blk(16, 32, 5, 2), *blk(32, 32, 5, 2))
                self.drop = nn.Dropout(0.1)
                self.head = nn.Linear(32, 4)

            def forward(self, x, amp=None):             # x [B, 256, 8], amp [B, 8]
                h = self.drop(self.f(x.transpose(1, 2)).mean(dim=2))
                return self.head(h if amp is None else torch.cat([h, amp], dim=-1))
        m = CNN()
        if family == "N1amp":                           # Linear(32 + 8, 4), amp columns = 0
            new = nn.Linear(32 + 8, 4)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :32].copy_(m.head.weight)
                new.bias.copy_(m.head.bias)
            m.head = new
        return m
    if family == "N2":
        return nn.Sequential(nn.Flatten(), nn.Linear(SEQ * NCH, 5), nn.ReLU(), nn.Dropout(0.1),
                             nn.Linear(5, 4))
    raise ValueError(family)


def amp_input(family, logsig, stats, torch, gen=None, train=False):
    """Standardized amplitude features for amplitude families (logsig: [B, 8] tensor)."""
    f = logsig
    if family == "T3c":
        f = f - f.mean(dim=1, keepdim=True)
    if train and family == "T3a":
        f = f + (torch.rand(f.shape[0], 1, device=f.device, generator=gen) * 2 - 1) * np.log(2.0)
    if train and family == "T3b":
        f = f + (torch.rand(f.shape, device=f.device, generator=gen) * 2 - 1) * np.log(1.5)
    return (f - stats[0]) / stats[1]


def amp_stats(family, logsig_train):
    f = logsig_train - logsig_train.mean(1, keepdims=True) if family == "T3c" else logsig_train
    mu, sd = f.mean(0), f.std(0)
    return mu, np.where(sd < 1e-12, 1.0, sd)


# =========================================================================== gpu jobs
def _forward(model, family, xb, zb):
    return model(xb, zb) if family in AMP_FAMILIES else model(xb)


def _logits(model, family, X, LS, stats, torch, device, rows=None, gains=None, bs=2048):
    """X / LS: GPU tensors (pool) indexed by rows, or host arrays (rows=None)."""
    model.eval()
    out = []
    n = len(rows) if rows is not None else len(X)
    st = (torch.tensor(stats[0], dtype=torch.float32, device=device),
          torch.tensor(stats[1], dtype=torch.float32, device=device)) if stats else None
    lg = torch.tensor(np.log(gains), dtype=torch.float32, device=device) if gains is not None else 0
    with torch.no_grad():
        for i in range(0, n, bs):
            if rows is not None:
                r = torch.as_tensor(rows[i:i + bs], device=device)
                xb, ls = X[r], (LS[r] if LS is not None else None)
            else:
                xb = torch.as_tensor(np.ascontiguousarray(X[i:i + bs]), device=device)
                ls = torch.as_tensor(np.log(np.asarray(LS[i:i + bs], np.float64) + AMP_EPS)
                                     .astype(np.float32), device=device) if LS is not None else None
            zb = amp_input(model._family, ls + lg, st, torch) if model._family in AMP_FAMILIES else None
            out.append(_forward(model, model._family, xb, zb).float().cpu().numpy())
    return np.concatenate(out)


def run_gpu_job(job, C, G, outdir, device):
    """Train (or load) one neural model and evaluate it. G: dict of GPU-resident arrays."""
    import torch
    import torch.nn as nn
    fam, seed = job["family"], job["seed"]
    d = Path(outdir) / job["id"]
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr_f, sel_f, rep_f = C.split_files(job["split"], job.get("frac"), job.get("subset_seed"))
    rtr, rsel = C.rows_of_files(tr_f), C.rows_of_files(sel_f)
    ytr = C.y_pool[rtr]
    logsig = G["logsig"]                                       # [Npool, 8] GPU
    stats = amp_stats(fam, G["logsig_host"][rtr]) if fam in AMP_FAMILIES else None
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    model = build_model(fam).to(device)
    model._family = fam
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    history, best = [], (-1.0, 0, None)
    if job.get("checkpoint"):                                  # evaluation-only (SP02 reuse)
        import base64
        import io
        ck = torch.load(io.BytesIO(base64.b64decode(job["checkpoint"])), map_location="cpu",
                        weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        if job.get("checkpoint_stats"):
            stats = (np.asarray(job["checkpoint_stats"][0]), np.asarray(job["checkpoint_stats"][1]))
        best = (ck.get("best_val_macro_f1", -1), ck.get("best_epoch", 0), None)
    else:
        counts = np.bincount(ytr, minlength=4).astype(np.float64)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(len(ytr) / (4 * np.maximum(counts, 1)),
                                                       dtype=torch.float32, device=device))
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        order = torch.Generator().manual_seed(seed)
        dgen = torch.Generator(device=device).manual_seed(seed)
        st = (torch.tensor(stats[0], dtype=torch.float32, device=device),
              torch.tensor(stats[1], dtype=torch.float32, device=device)) if stats else None
        rtr_t = torch.as_tensor(rtr, device=device)
        ytr_t = torch.as_tensor(ytr, device=device)
        stale, budget = 0, job.get("epochs", EPOCHS)
        for epoch in range(1, budget + 1):
            model.train()
            te, tl, tc = time.time(), 0.0, 0
            perm = torch.randperm(len(rtr), generator=order).to(device)
            for i in range(0, len(perm), BATCH):
                b = perm[i:i + BATCH]
                r = rtr_t[b]
                if job.get("noise_aug"):
                    zb = G["z"][r].float()                     # train rows < ntr: z row == pool row
                    B = zb.shape[0]
                    snr = torch.rand(B, 1, NCH, device=device, generator=dgen) * 30.0
                    on = (torch.rand(B, 1, 1, device=device, generator=dgen) < TRAIN_NOISE_P).float()
                    zb = zb + on * 10 ** (-snr / 20) * torch.randn(zb.shape, device=device,
                                                                   generator=dgen)
                    mu, sd = zb.mean(1, keepdim=True), zb.std(1, unbiased=False, keepdim=True)
                    xb = ((zb - mu) / sd.clamp_min(1e-8)).view(B, SEQ, FACTOR, NCH).mean(2)
                    ls = logsig[r] + torch.log(sd[:, 0, :])
                else:
                    xb, ls = G["tok"][r], logsig[r]
                zin = amp_input(fam, ls, st, torch, dgen, train=True) if fam in AMP_FAMILIES else None
                opt.zero_grad(set_to_none=True)
                out = _forward(model, fam, xb, zin)
                loss = crit(out, ytr_t[b])
                loss.backward()
                opt.step()
                tl += loss.item() * len(b)
                tc += (out.argmax(1) == ytr_t[b]).sum().item()
            lg = _logits(model, fam, G["tok"], logsig, stats, torch, device, rows=rsel)
            m = metrics_from_cm(cm_of(lg.argmax(1), C.y_pool[rsel]))
            history.append({"epoch": epoch, "train_loss": tl / len(rtr), "train_acc": tc / len(rtr),
                            "sel_macro_f1": m["macro_f1"], "sel_balanced_accuracy":
                            m["balanced_accuracy"], "sel_normal_recall": m["normal_recall"],
                            "seconds": time.time() - te})
            print(f"[{job['id']}] ep{epoch} loss={tl / len(rtr):.4f} sel_mF1={m['macro_f1']:.4f} "
                  f"({time.time() - te:.0f}s)", flush=True)
            if m["macro_f1"] > best[0] + 1e-12:
                best, stale = (m["macro_f1"], epoch, copy.deepcopy(model.state_dict())), 0
            else:
                stale += 1
                if stale >= job.get("patience", PATIENCE):
                    break
        model.load_state_dict(best[2])
        torch.save({"model_state_dict": best[2], "family": fam, "seed": seed, "job": job,
                    "best_epoch": best[1], "best_sel_macro_f1": best[0],
                    "amp_stats": [s.tolist() for s in stats] if stats else None}, d / "best.pt")
    train_s = time.time() - t0
    res = {"job": {k: v for k, v in job.items() if k not in ("checkpoint",)}, "params": n_params,
           "best_epoch": best[1], "best_sel_macro_f1": best[0], "epochs_run": len(history),
           "train_seconds": train_s, "train_windows": int(len(rtr)), "train_files": int(len(tr_f)),
           "device": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
           "amp_stats": [s.tolist() for s in stats] if stats else None}
    preds = {}
    lg = _logits(model, fam, G["tok"], logsig, stats, torch, device, rows=rsel)
    preds["sel_logits"] = lg.astype(np.float32)
    preds["sel_y"], preds["sel_fid"] = C.y_pool[rsel].astype(np.int8), C.fid_pool[rsel].astype(np.int16)
    res["selection"] = short(metrics_from_cm(cm_of(lg.argmax(1), C.y_pool[rsel])))
    res["selection"]["confusion"] = cm_of(lg.argmax(1), C.y_pool[rsel]).tolist()
    if rep_f is not None:                                     # generalization report set
        rrep = C.rows_of_files(rep_f)
        lg = _logits(model, fam, G["tok"], logsig, stats, torch, device, rows=rrep)
        preds["report_logits"] = lg.astype(np.float32)
        preds["report_y"] = C.y_pool[rrep].astype(np.int8)
        preds["report_fid"] = C.fid_pool[rrep].astype(np.int16)
        m = metrics_from_cm(cm_of(lg.argmax(1), C.y_pool[rrep]))
        res["report"] = {**short(m), "confusion": m["confusion"]}
    if job["split"] == "random" and job.get("robustness", True):
        yv = C.y_pool[rsel]
        res["noise"], noise_pred = {}, []
        for snr in SNRS:
            X, S = C.load(f"val_n{snr}_tok"), C.load(f"val_n{snr}_sig")
            p = _logits(model, fam, X, S, stats, torch, device).argmax(1)
            noise_pred.append(p.astype(np.int8))
            res["noise"][str(snr)] = short(metrics_from_cm(cm_of(p, yv)))
        preds["noise_pred"] = np.stack(noise_pred)
        if fam in AMP_FAMILIES:
            res["gain"], gp = {}, []
            for name, kind, g in gain_scenarios():
                p = _logits(model, fam, G["tok"], logsig, stats, torch, device, rows=rsel,
                            gains=g).argmax(1)
                gp.append(p.astype(np.int8))
                res["gain"][name] = {"kind": kind, "gains": g.tolist(),
                                     **short(metrics_from_cm(cm_of(p, yv)))}
            preds["gain_pred"] = np.stack(gp)
            res["grs"] = float(np.mean([res["gain"][s]["balanced_accuracy"] for s in GRS_SCENARIOS]))
            res["combined"], cp = {}, []
            for name, snr, g in COMBINED:
                X, S = C.load(f"val_n{snr}_tok"), C.load(f"val_n{snr}_sig")
                S = np.asarray(S, np.float64) * np.asarray(g)
                p = _logits(model, fam, X, S, stats, torch, device).argmax(1)
                cp.append(p.astype(np.int8))
                res["combined"][name] = short(metrics_from_cm(cm_of(p, yv)))
            preds["combined_pred"] = np.stack(cp)
        else:
            res["gain"] = "invariant by construction: input = z-scored tokens only"
            res["combined"] = {name: res["noise"][str(snr)] for name, snr, _ in COMBINED}
    res["total_seconds"] = time.time() - t0
    (d / "history.json").write_text(jdump(history))
    (d / "result.json").write_text(jdump(res))
    np.savez_compressed(d / "preds.npz", **preds)
    return res


def _worker(args):
    """One process: CUDA device fixed by CUDA_VISIBLE_DEVICES; runs its job list."""
    import torch
    jobs = json.loads(Path(args.jobs).read_text())
    C = Cache(args.cache)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    need_z = any(j.get("noise_aug") for j in jobs)
    G = {}
    t0 = time.time()

    def to_dev(name, rows=None, dtype=None):
        a = C.load(name)
        parts = []
        for i in range(0, len(a), 20000):
            parts.append(torch.as_tensor(np.ascontiguousarray(a[i:i + 20000])).to(device))
        return torch.cat(parts)
    G["tok"] = torch.cat([to_dev("tok_train"), to_dev("tok_val")])
    sig = np.concatenate([C.load("sig_train", False), C.load("sig_val", False)]).astype(np.float64)
    G["logsig_host"] = np.log(sig + AMP_EPS)
    G["logsig"] = torch.as_tensor(G["logsig_host"].astype(np.float32), device=device)
    if need_z:
        G["z"] = to_dev("z_train")
    print(f"[worker {args.worker}] data on {device} in {time.time() - t0:.0f}s; "
          f"{len(jobs)} jobs", flush=True)
    for job in jobs:
        tj = time.time()
        try:
            run_gpu_job(job, C, G, args.out, device)
            print(f"[worker {args.worker}] DONE {job['id']} {time.time() - tj:.0f}s", flush=True)
        except Exception:
            import traceback
            (Path(args.out) / f"FAILED_{job['id']}.txt").write_text(traceback.format_exc())
            print(f"[worker {args.worker}] FAILED {job['id']}\n{traceback.format_exc()}", flush=True)
        torch.cuda.empty_cache()


def _copy_meta(cache, out):
    (out / "cache_meta.json").write_text((Path(cache) / "meta.json").read_text())


def cmd_gpu(args):
    """Distribute a job list over workers (args.workers_per_gpu per visible GPU)."""
    jobs = json.loads(Path(args.jobs).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _copy_meta(args.cache, out)
    ngpu = max(1, int(os.environ.get("SP03_NGPU", "0")) or _ngpu())
    nw = ngpu * args.workers_per_gpu
    # greedy balance by estimated cost; noise-aug jobs only on the first worker of a GPU
    lanes = [[] for _ in range(nw)]
    load = np.zeros(nw)
    for j in sorted(jobs, key=lambda j: -j.get("cost", 1.0)):
        allowed = [w for w in range(nw) if not j.get("noise_aug") or w % args.workers_per_gpu == 0]
        w = min(allowed, key=lambda w: load[w])
        lanes[w].append(j)
        load[w] += j.get("cost", 1.0)
    procs = []
    t0 = time.time()
    for w, lane in enumerate(lanes):
        if not lane:
            continue
        jf = out / f"jobs_worker{w}.json"
        jf.write_text(jdump(lane))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(w // args.workers_per_gpu))
        log = open(out / f"worker{w}.log", "w")
        procs.append((subprocess.Popen([sys.executable, "-m", "tools.research.sp03_benchmark",
                                        "worker", "--jobs", str(jf), "--cache", args.cache,
                                        "--out", str(out), "--worker", str(w)],
                                       env=env, stdout=log, stderr=subprocess.STDOUT), log, w))
    for p, log, w in procs:
        p.wait()
        log.close()
        print(f"[gpu] worker {w} exit {p.returncode} after {time.time() - t0:.0f}s", flush=True)
        print((out / f"worker{w}.log").read_text()[-3000:], flush=True)
    done = {p.name for p in out.iterdir() if (p / "result.json").exists()}
    summary = {"jobs": [j["id"] for j in jobs], "done": sorted(done),
               "failed": [j["id"] for j in jobs if j["id"] not in done],
               "wall_seconds": time.time() - t0, "gpus": ngpu, "workers": nw}
    (out / "run_summary.json").write_text(jdump(summary))
    print(jdump(summary), flush=True)


def _ngpu():
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


# =========================================================================== classical
def _feat(kind, spec, logsig):
    n = len(logsig)
    if kind == "amp":
        return logsig
    if kind == "spec":
        return spec.reshape(n, -1)
    return np.concatenate([spec.reshape(n, -1), logsig], axis=1)


def _clf(kind, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced",
                                                                  max_iter=5000))
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)


def hgb_stats(clf):
    pred = clf._predictors
    nodes = [len(p.nodes) for it in pred for p in it]
    depth = []
    for it in pred:
        for p in it:
            nd = p.nodes
            dmax, stack = 0, [(0, 0)]
            while stack:
                i, dd = stack.pop()
                dmax = max(dmax, dd)
                if not nd[i]["is_leaf"]:
                    stack += [(nd[i]["left"], dd + 1), (nd[i]["right"], dd + 1)]
            depth.append(dmax)
    leaves = [int(p.nodes["is_leaf"].sum()) for it in pred for p in it]
    return {"iterations": int(clf.n_iter_), "trees": len(nodes), "total_nodes": int(sum(nodes)),
            "total_leaves": int(sum(leaves)), "max_depth": int(max(depth)),
            "mean_depth": float(np.mean(depth)),
            "storage_bytes_estimate": int(sum(nodes) * 12),   # feat 2B, thr 4B, 2x child 2B, value 2B
            "comparisons_per_window_max": int(sum(depth))}


def _noisy_train_features(C, rows, seed):
    """Noise-augmented training features (same recipe as the neural noise_aug)."""
    from src.data.token_aggregation import aggregate_mean_float  # noqa: F401
    Z = C.load("z_train")
    sig = np.concatenate([C.load("sig_train", False), C.load("sig_val", False)])
    rng = np.random.default_rng([NOISE_SEED, 11, seed])
    spec, ls = [], []
    for i in range(0, len(rows), 4096):
        r = rows[i:i + 4096]
        z = np.asarray(Z[r], dtype=np.float32)
        B = len(r)
        on = rng.random(B) < TRAIN_NOISE_P
        snr = rng.uniform(*TRAIN_NOISE_SNR, size=(B, 1, NCH))
        z = z + (on[:, None, None] * 10 ** (-snr / 20)).astype(np.float32) * rng.standard_normal(
            z.shape, dtype=np.float32)
        sd = z.std(axis=1)
        tok = ((z - z.mean(1, keepdims=True)) / np.maximum(sd[:, None, :], 1e-8)).reshape(
            B, SEQ, FACTOR, NCH).mean(2)
        spec.append(spec_features(tok))
        ls.append(np.log(sig[r].astype(np.float64) * sd + AMP_EPS))
    return np.concatenate(spec), np.concatenate(ls)


def run_classical_job(job, C, D, outdir):
    from threadpoolctl import threadpool_limits
    d = Path(outdir) / job["id"]
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr_f, sel_f, rep_f = C.split_files(job["split"], job.get("frac"), job.get("subset_seed"))
    rtr, rsel = C.rows_of_files(tr_f), C.rows_of_files(sel_f)
    with threadpool_limits(job.get("threads", 1)):
        if job.get("noise_aug"):
            spec_tr, ls_tr = _noisy_train_features(C, rtr, job["seed"])
        else:
            spec_tr, ls_tr = D["spec"][rtr], D["logsig"][rtr]
        clf = _clf(job["clf"], job["seed"])
        tf = time.time()
        clf.fit(_feat(job["feat"], spec_tr, ls_tr), C.y_pool[rtr])
        fit_s = time.time() - tf
        del spec_tr, ls_tr
        res = {"job": job, "fit_seconds": fit_s, "train_windows": int(len(rtr)),
               "train_files": int(len(tr_f))}
        if job["clf"] == "HGB":
            res["model_stats"] = hgb_stats(clf)
        else:
            res["model_stats"] = {"coefficients": int(clf[-1].coef_.size + clf[-1].intercept_.size),
                                  "scaler_constants": int(2 * clf[0].mean_.size)}
        preds = {}

        def pred(spec, ls):
            return clf.predict(_feat(job["feat"], spec, ls)).astype(np.int8)
        p = pred(D["spec"][rsel], D["logsig"][rsel])
        preds["sel_pred"] = p
        preds["sel_y"], preds["sel_fid"] = (C.y_pool[rsel].astype(np.int8),
                                            C.fid_pool[rsel].astype(np.int16))
        m = metrics_from_cm(cm_of(p, C.y_pool[rsel]))
        res["selection"] = {**short(m), "confusion": m["confusion"]}
        if rep_f is not None:
            rrep = C.rows_of_files(rep_f)
            p = pred(D["spec"][rrep], D["logsig"][rrep])
            preds["report_pred"] = p
            preds["report_y"] = C.y_pool[rrep].astype(np.int8)
            preds["report_fid"] = C.fid_pool[rrep].astype(np.int16)
            m = metrics_from_cm(cm_of(p, C.y_pool[rrep]))
            res["report"] = {**short(m), "confusion": m["confusion"]}
        if job["split"] == "random" and job.get("robustness", True):
            yv = C.y_pool[rsel]
            res["noise"], npred = {}, []
            for snr in SNRS:
                S = np.log(np.asarray(C.load(f"val_n{snr}_sig", False), np.float64) + AMP_EPS)
                p = pred(C.load(f"val_n{snr}_spec", False), S)
                npred.append(p)
                res["noise"][str(snr)] = short(metrics_from_cm(cm_of(p, yv)))
            preds["noise_pred"] = np.stack(npred)
            if job["feat"] != "spec":
                res["gain"], gp = {}, []
                for name, kind, g in gain_scenarios():
                    p = pred(D["spec"][rsel], D["logsig"][rsel] + np.log(g))
                    gp.append(p)
                    res["gain"][name] = {"kind": kind, "gains": g.tolist(),
                                         **short(metrics_from_cm(cm_of(p, yv)))}
                preds["gain_pred"] = np.stack(gp)
                res["grs"] = float(np.mean([res["gain"][s]["balanced_accuracy"]
                                            for s in GRS_SCENARIOS]))
                res["combined"], cp = {}, []
                for name, snr, g in COMBINED:
                    S = np.log(np.asarray(C.load(f"val_n{snr}_sig", False), np.float64)
                               * np.asarray(g) + AMP_EPS)
                    p = pred(C.load(f"val_n{snr}_spec", False), S)
                    cp.append(p)
                    res["combined"][name] = short(metrics_from_cm(cm_of(p, yv)))
                preds["combined_pred"] = np.stack(cp)
            else:
                res["gain"] = "invariant by construction: spectral features of z-scored tokens"
                res["combined"] = {name: res["noise"][str(snr)] for name, snr, _ in COMBINED}
    res["total_seconds"] = time.time() - t0
    (d / "result.json").write_text(jdump(res))
    np.savez_compressed(d / "preds.npz", **preds)
    return job["id"], res["selection"]["balanced_accuracy"], time.time() - t0


_CD = {}


def _cls_init(cache):
    C = Cache(cache)
    spec = np.concatenate([C.load("spec_train", False), C.load("spec_val", False)])
    sig = np.concatenate([C.load("sig_train", False), C.load("sig_val", False)])
    _CD.update(C=C, D={"spec": spec, "logsig": np.log(sig.astype(np.float64) + AMP_EPS)})


def _cls_run(args):
    job, out = args
    try:
        return run_classical_job(job, _CD["C"], _CD["D"], out)
    except Exception:
        import traceback
        (Path(out) / f"FAILED_{job['id']}.txt").write_text(traceback.format_exc())
        return job["id"], None, 0.0


def cmd_classical(args):
    jobs = json.loads(Path(args.jobs).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _copy_meta(args.cache, out)
    t0 = time.time()
    jobs = sorted(jobs, key=lambda j: -j.get("cost", 1.0))
    with Pool(args.workers, initializer=_cls_init, initargs=(args.cache,)) as pool:
        for jid, bal, s in pool.imap_unordered(_cls_run, [(j, str(out)) for j in jobs]):
            print(f"[classical] {jid} bal={bal} {s:.0f}s (t={time.time() - t0:.0f}s)", flush=True)
    done = {p.name for p in out.iterdir() if (p / "result.json").exists()}
    (out / "run_summary.json").write_text(jdump({
        "jobs": [j["id"] for j in jobs], "failed": [j["id"] for j in jobs if j["id"] not in done],
        "wall_seconds": time.time() - t0, "workers": args.workers}))


# =========================================================================== job sets
def jobset(name, t3="T3c"):
    J = []

    def g(fam, seed=42, split="random", cost=1.0, **kw):
        jid = f"{fam}_{split}_s{seed}" + "".join(f"_{k}{v}" for k, v in kw.items()
                                                 if k not in ("subset_seed",))
        if "subset_seed" in kw:
            jid += f"_ss{kw['subset_seed']}"
        J.append({"id": jid, "family": fam, "seed": seed, "split": split, "cost": cost, **kw})
    if name == "r1":          # E1 screening (seed 42) + E2/E3 evaluation of each model
        for fam, c in (("T1", 3), ("T2", 3), ("T3a", 3), ("T3b", 3), ("T3c", 3), ("N1", 1),
                       ("N2", 0.5)):
            g(fam, cost=c)
    elif name == "r2":        # multi-seed + matched noise-augmented training
        for seed in (1, 2):
            for fam, c in (("T1", 3), ("T2", 3), (t3, 3), ("N1", 1), ("N2", 0.5)):
                g(fam, seed=seed, cost=c)
        for fam, c in (("T1", 4), (t3, 4), ("N1", 2)):
            g(fam, cost=c, noise_aug=1)
    elif name == "r3a":       # E4 generalization
        for split in ("sev_mid", "sev_max_nmid", "speed_mid"):
            for fam, c in (("T1", 2.5), ("T2", 2.5), (t3, 2.5), ("N1", 1)):
                g(fam, split=split, cost=c)
    elif name == "r3b":       # E5 data efficiency (seed = subset seed)
        for frac in (0.05, 0.1, 0.25, 0.5):
            seeds = (42, 1, 2) if frac < 0.5 else (42,)
            for s in seeds:
                for fam, c in (("T1", 3 * frac + 0.1), ("N1", frac + 0.05)):
                    g(fam, seed=s, cost=c, frac=frac, subset_seed=s)
            g("T2", cost=3 * frac + 0.1, frac=frac, subset_seed=42)
    elif name == "c2amp":     # amplitude-aware CNN (2x2 control: T1/T2 x N1/N1amp)
        for seed in (42, 1, 2):
            g("N1amp", seed=seed, cost=1.2)
        for split in ("sev_mid", "sev_max_nmid", "speed_mid"):
            g("N1amp", split=split, cost=0.8)
    elif name == "classical":
        for clf in ("LR", "HGB"):
            for feat in ("amp", "spec", "spec_amp"):
                for seed in ((42,) if clf == "LR" else (42, 1, 2)):
                    J.append({"id": f"{clf}_{feat}_random_s{seed}", "clf": clf, "feat": feat,
                              "seed": seed, "split": "random", "cost": 3 if clf == "HGB" else 2})
            for feat in ("spec", "spec_amp"):
                J.append({"id": f"{clf}_{feat}_random_s42_noiseaug", "clf": clf, "feat": feat,
                          "seed": 42, "split": "random", "noise_aug": 1, "cost": 4})
                for split in ("sev_mid", "sev_max_nmid", "speed_mid"):
                    J.append({"id": f"{clf}_{feat}_{split}_s42", "clf": clf, "feat": feat,
                              "seed": 42, "split": split, "cost": 2})
                for frac in (0.05, 0.1, 0.25, 0.5):
                    for s in ((42, 1, 2) if frac < 0.5 else (42,)):
                        J.append({"id": f"{clf}_{feat}_random_s{s}_frac{frac}_ss{s}", "clf": clf,
                                  "feat": feat, "seed": s, "split": "random", "frac": frac,
                                  "subset_seed": s, "robustness": False, "cost": frac + 0.1})
    else:
        raise ValueError(name)
    return J


def cmd_jobs(args):
    Path(args.out).write_text(jdump(jobset(args.set, args.t3)))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cache")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-files", type=int, default=0)
    p = sub.add_parser("gpu")
    p.add_argument("--jobs", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers-per-gpu", type=int, default=2)
    p = sub.add_parser("worker")
    for a in ("--jobs", "--cache", "--out"):
        p.add_argument(a, required=True)
    p.add_argument("--worker", type=int, default=0)
    p = sub.add_parser("classical")
    p.add_argument("--jobs", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("jobs")
    p.add_argument("--set", required=True)
    p.add_argument("--t3", default="T3c")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    {"cache": cmd_cache, "gpu": cmd_gpu, "worker": _worker, "classical": cmd_classical,
     "jobs": cmd_jobs}[args.cmd](args)


if __name__ == "__main__":
    main()
