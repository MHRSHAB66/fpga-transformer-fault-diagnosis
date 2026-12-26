"""SP03 follow-up training / evaluation harness (Kaggle side; see preregistration.json).

  cache   (CPU)  the 1,560 train+validation recordings as a file-normalized float16 signal
                 [files, 250000, 8] plus per-file mean/std; the original test split is never read
  run     (GPU)  one worker per GPU; workers claim jobs from a shared list (atomic claim files),
                 skip jobs already finished in this or any attached earlier output, and stop
                 claiming at a deadline so the session ends cleanly
  parity  (any)  tokens from the cache vs. the project pipeline on a few recordings

Windows are cut, z-scored per window and channel and mean-aggregated on the GPU. Because the
per-window z-score is invariant to the per-file affine normalization, the tokens equal the
project pipeline (src normalize_windows_array + aggregate_mean_float) up to float16 rounding.

Job fields: id, model (sp03f_models spec), protocol, seed, window, factor, agg (mean | decim |
none), recipe (R0 | R1 | dict overrides), amp (0/8) + gain_aug, noise_aug, label_shuffle
(recording | window), frac + subset_seed, robust (run the robustness suite), quant (PTQ bits),
from_ckpt (id of a finished job under --previous: evaluate its best.pt, no training).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CLASSES = ["normal", "imbalance", "misalignment", "bearing_fault"]
NCH, ROWS = 8, 250000
SEL_SEED = 20261225
EPS = 1e-8
SEL_CAP, TRAIN_PROBE = 40000, 20000
SNRS = [30, 20, 10, 5, 0, -5]
PREVIOUS = []                                    # roots searched for from_ckpt (set by worker)
CALIBRATION = {"cal_b1_sensor_x1.2": [1, 1.2, 1.2, 1.2, 1, 1, 1, 1],
               "cal_b2_sensor_x0.8": [1, 1, 1, 1, 0.8, 0.8, 0.8, 1],
               "cal_mic_preamp_x0.5": [1, 1, 1, 1, 1, 1, 1, 0.5],
               "cal_accel_amp_x2": [1, 2, 2, 2, 2, 2, 2, 1]}
RECIPES = {
    "R0": dict(opt="adam", lr=1e-3, wd=0.0, batch=64, sched="const", warmup=0, epochs=60,
               epoch_windows=None, patience=12, clip=None),
    "R1": dict(opt="adamw", lr=1e-3, wd=0.05, batch=128, sched="cosine", warmup=2, epochs=40,
               epoch_windows=65536, patience=None, clip=1.0),
}


def jdump(obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o).__name__)
    return json.dumps(obj, default=conv, indent=1)


def recipe_of(job):
    r = job.get("recipe", "R1")
    if isinstance(r, str):
        return dict(RECIPES[r])
    base = dict(RECIPES[r.get("base", "R1")])
    base.update({k: v for k, v in r.items() if k != "base"})
    return base


# =========================================================================== cache
def _cache_one(path):
    from src.data.load_data import load_one_csv
    from src.data.prepare_dataset import preprocess_dataframe
    df = preprocess_dataframe(load_one_csv(path))
    if df is None:
        raise RuntimeError(f"dropped by preprocessing: {path}")
    v = df.to_numpy(copy=True).astype(np.float32).astype(np.float64)
    if v.shape[0] < ROWS or v.shape[1] != NCH:
        raise RuntimeError(f"unexpected shape {v.shape}: {path}")
    v = v[:ROWS]
    m, s = v.mean(0), v.std(0)
    z = ((v - m) / np.where(s > 0, s, 1.0)).astype(np.float16)
    return z, np.stack([m, s])


def cmd_cache(args):
    from src.config import LABEL_MAP
    from tools.research.sp02_amplitude import split_index
    from tools.research.sp03_benchmark import condition_of
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, va, te = split_index(args.raw_dir)
    assert not set(te["filepath"]) & (set(tr["filepath"]) | set(va["filepath"]))
    files = ([(str(p), l, "train") for p, l in zip(tr["filepath"], tr["label"])]
             + [(str(p), l, "val") for p, l in zip(va["filepath"], va["label"])])
    if args.max_files:                                   # local smoke test only
        keep, seen = [], {}
        for f in files:
            k = (f[1], f[2])
            if seen.get(k, 0) < args.max_files:
                keep.append(f)
                seen[k] = seen.get(k, 0) + 1
        files = keep
    sig = np.lib.format.open_memmap(out / "signal.npy", mode="w+", dtype=np.float16,
                                    shape=(len(files), ROWS, NCH))
    stats = np.zeros((len(files), 2, NCH))
    t0 = time.time()
    with Pool(args.workers, maxtasksperchild=50) as pool:
        for i, (z, st) in enumerate(pool.imap(_cache_one, [f[0] for f in files], chunksize=2)):
            sig[i] = z
            stats[i] = st
            if (i + 1) % 100 == 0:
                print(f"[cache] {i + 1}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    sig.flush()
    np.save(out / "file_stats.npy", stats)
    meta = {"files": [{"path": p.replace("\\", "/").split("/mafaulda/", 1)[-1], "label": LABEL_MAP[l],
                       "split": s, "cond": condition_of(p), "speed": float(Path(p).stem)}
                      for p, l, s in files],
            "rows": ROWS, "test_files_listed_not_loaded": len(te), "max_files": args.max_files,
            "seconds": time.time() - t0,
            "contents": {"signal": "float16 [F, 250000, 8] = (x - file mean) / file std",
                         "file_stats": "float64 [F, 2, 8] = file mean, file std"}}
    (out / "meta.json").write_text(jdump(meta))
    print(f"[cache] done {len(files)} files {meta['seconds']:.0f}s", flush=True)


# =========================================================================== protocols
def _carve(fids, cond, frac, salt):
    """Per setup, max(1, round(frac * n)) recordings, fixed by SEL_SEED and the setup name."""
    sel = []
    for c in sorted(set(cond[fids])):
        idx = fids[cond[fids] == c]
        rng = np.random.default_rng([SEL_SEED, salt, zlib.crc32(c.encode())])
        k = max(1, int(round(frac * len(idx)))) if len(idx) > 1 else 0
        sel.extend(rng.permutation(idx)[:k].tolist())
    return np.sort(np.asarray(sel, dtype=int))


def protocol_files(meta, name, frac=None, subset_seed=None):
    """(train, select, report) file-index arrays over the cache file list."""
    from tools.research.sp03_benchmark import gen_assign, subset_files
    F = meta["files"]
    split = np.array([f["split"] for f in F])
    cond = np.array([f["cond"] for f in F])
    speed = np.array([f["speed"] for f in F])
    label = np.array([f["label"] for f in F])
    allf = np.arange(len(F))
    level = np.array([c.split("/")[-1] for c in cond])
    if name == "random_sp03":
        tr, se, re = allf[split == "train"], allf[split == "val"], allf[split == "val"]
    elif name == "random_p2":
        orig = allf[split == "train"]
        se = _carve(orig, cond, 0.15, 1)
        tr, re = np.setdiff1d(orig, se), allf[split == "val"]
    elif name in ("speed_mid", "sev_mid", "sev_max_nmid"):
        tag = gen_assign(name, cond, speed)
        tr, se, re = allf[tag == "train"], allf[tag == "val"], allf[tag == "test"]
    elif name in ("bear35", "imb35"):
        k = 3 if name == "bear35" else 1
        rep_lvl, sel_lvl = ("35g", "20g") if k == 3 else ("35g", "30g")
        re = allf[(label == k) & (level == rep_lvl)]
        held = allf[(label == k) & (level == sel_lvl)]
        rest = np.setdiff1d(allf, np.concatenate([re, held]))
        other = rest[label[rest] != k]
        se = np.sort(np.concatenate([held, _carve(other, cond, 0.15, 2 + k)]))
        tr = np.setdiff1d(rest, se)
    else:
        raise ValueError(name)
    if frac and frac < 1:
        tr = tr[subset_files(label[tr], frac, subset_seed)]
    assert not (set(tr) & set(se)) and not (set(tr) & set(re)), name
    return tr, se, re


def windows_of(fids, W, stride):
    starts = np.arange(0, ROWS - W + 1, stride)
    return np.repeat(fids, len(starts)), np.tile(starts, len(fids))


# =========================================================================== GPU data
class GData:
    def __init__(self, cache, device):
        import torch
        self.root = Path(cache)
        self.meta = json.loads((self.root / "meta.json").read_text())
        self.label = np.array([f["label"] for f in self.meta["files"]])
        sig = np.load(self.root / "signal.npy", mmap_mode="r")
        self.sig = torch.empty((sig.shape[0] * ROWS, NCH), dtype=torch.float16, device=device)
        for i in range(0, len(sig), 32):                              # filled in place: no copy
            blk = torch.from_numpy(np.ascontiguousarray(sig[i:i + 32])).view(-1, NCH)
            self.sig[i * ROWS:i * ROWS + len(blk)] = blk.to(device)
        self.fstd = torch.tensor(np.load(self.root / "file_stats.npy")[:, 1], dtype=torch.float32,
                                 device=device)                      # [F, 8]
        self.device = device

    def batch(self, fid, start, W, factor, agg="mean", pert=None, gen=None):
        """Tokens [B, W/factor, 8] and ln(raw window sigma) [B, 8] for windows (fid, start)."""
        import torch
        dev = self.device
        f = torch.as_tensor(fid, device=dev, dtype=torch.long)
        s = torch.as_tensor(start, device=dev, dtype=torch.long)
        ar = torch.arange(W, device=dev)
        if pert and pert[0] == "circ":                               # circular shift in window
            ar = (ar - int(pert[1])) % W
        x = self.sig[(f * ROWS + s)[:, None] + ar[None, :]].float()   # [B, W, 8]
        z, sd = _zscore(x, self.fstd[f])
        if pert and pert[0] not in ("circ", "offset"):
            z = _perturb(z, pert, gen)
            z2, sd2 = _zscore(z, torch.ones_like(sd))
            sd = sd * sd2                                            # sigma' = sigma std(z')
            z = z2
        return _aggregate(z, factor, agg), torch.log(sd + EPS)


def _zscore(x, fstd):
    mu = x.mean(1, keepdim=True)
    sd = x.std(1, unbiased=False, keepdim=True)                      # in file-std units
    raw_sd = sd[:, 0, :] * fstd
    safe = torch_where(raw_sd < EPS, 1.0, sd[:, 0, :])
    return (x - mu) / safe[:, None, :], raw_sd


def torch_where(c, a, b):
    import torch
    return torch.where(c, torch.as_tensor(a, dtype=b.dtype, device=b.device), b)


_FIR = {}


def _aggregate(z, factor, agg):
    import torch
    if factor == 1 or agg == "none":
        return z
    B, W, C = z.shape
    if agg == "mean":
        return z.view(B, W // factor, factor, C).mean(2)
    if agg == "decim":                                   # 31-tap windowed-sinc low-pass + subsample
        key = (factor, z.device)
        if key not in _FIR:
            n = np.arange(31) - 15
            h = np.sinc(n / factor) / factor * np.hamming(31)
            _FIR[key] = torch.tensor(h / h.sum(), dtype=torch.float32, device=z.device).view(1, 1, -1)
        y = torch.nn.functional.conv1d(z.transpose(1, 2).reshape(B * C, 1, W), _FIR[key],
                                       padding=15)
        return y.view(B, C, W)[:, :, ::factor].transpose(1, 2).contiguous()
    raise ValueError(agg)


def _perturb(z, pert, gen):
    import torch
    kind = pert[0]
    if kind in ("white", "pink", "impulse"):
        k = 10 ** (-float(pert[1]) / 20)
        if kind == "white":
            e = torch.randn(z.shape, device=z.device, generator=gen)
        elif kind == "pink":
            e = torch.randn(z.shape, device=z.device, generator=gen)
            E = torch.fft.rfft(e, dim=1)
            f = torch.arange(E.shape[1], device=z.device, dtype=torch.float32)
            E = E / torch.sqrt(f.clamp_min(1.0))[None, :, None]
            E[:, 0] = 0
            e = torch.fft.irfft(E, n=z.shape[1], dim=1)
            e = e / e.std(1, keepdim=True).clamp_min(1e-12)
        else:
            p = 1e-3
            on = (torch.rand(z.shape, device=z.device, generator=gen) < p).float()
            sign = torch.where(torch.rand(z.shape, device=z.device, generator=gen) < 0.5, -1.0, 1.0)
            e = on * sign / math.sqrt(p)
        return z + k * e
    if kind == "drop":
        z = z.clone()
        z[:, :, list(pert[1])] = 0.0
        return z
    if kind == "clip":
        c = float(pert[1]) * z.abs().amax(1, keepdim=True)
        return torch.maximum(torch.minimum(z, c), -c)
    raise ValueError(pert)


# =========================================================================== metrics
def cm_of(pred, y):
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (np.asarray(y, int), np.asarray(pred, int)), 1)
    return cm


def metrics(cm):
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm).astype(float)
    n_k = cm.sum(1)
    present = n_k > 0
    rec = tp / np.maximum(n_k, 1)
    prec = tp / np.maximum(cm.sum(0), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return {"accuracy": float(tp.sum() / max(cm.sum(), 1)),
            "balanced_accuracy": float(rec[present].mean()),
            "macro_f1": float(f1[present].mean()), "recall": rec.tolist(), "precision": prec.tolist(),
            "normal_recall": float(rec[0]) if present[0] else None,
            "false_alarm_rate": float(cm[0, 1:].sum() / n_k[0]) if present[0] else None,
            "fault_recall": float(cm[1:, 1:].sum() / max(cm[1:].sum(), 1)),
            "missed_fault_rate": float(cm[1:, 0].sum() / max(cm[1:].sum(), 1)),
            "classes_present": present.tolist(), "confusion": cm.tolist(), "windows": int(cm.sum())}


def recording_metrics(pred, y, fid):
    acc, votes, ys = [], [], []
    for f in np.unique(fid):
        m = fid == f
        acc.append(float((pred[m] == y[m]).mean()))
        votes.append(int(np.bincount(pred[m], minlength=4).argmax()))
        ys.append(int(y[m][0]))
    v = metrics(cm_of(votes, ys))
    return {"recordings": len(acc), "worst_recording_acc": float(min(acc)),
            "recordings_below_90pct": int(sum(a < 0.9 for a in acc)),
            "vote_balanced_accuracy": v["balanced_accuracy"], "vote_errors": int(sum(
                a != b for a, b in zip(votes, ys)))}


# =========================================================================== jobs
def build_job_model(job, L):
    from tools.research.sp03f_models import build
    spec = job["model"]
    if job.get("amp") and "amp=" not in spec:
        spec += ",amp=8"
    return build(spec, max_len=L)


class Evaluator:
    def __init__(self, D, job, model, amp_stats, torch):
        self.D, self.job, self.m, self.st, self.torch = D, job, model, amp_stats, torch
        self.W, self.f, self.agg = job.get("window", 1024), job.get("factor", 4), job.get("agg", "mean")

    def amp_in(self, ls, gains=None):
        if not self.job.get("amp"):
            return None
        if gains is not None:
            ls = ls + self.torch.log(self.torch.as_tensor(gains, dtype=ls.dtype, device=ls.device))
        return (ls - self.st[0]) / self.st[1]

    def logits(self, fid, start, pert=None, gains=None, bs=512, seed=0):
        torch = self.torch
        self.m.eval()
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16,
                                             enabled=self.D.device.type == "cuda"):
            for bi, i in enumerate(range(0, len(fid), bs)):
                gen = None
                if pert and pert[0] in ("white", "pink", "impulse"):
                    gen = torch.Generator(device=self.D.device).manual_seed(
                        zlib.crc32(f"{pert}".encode()) * 100003 + bi + seed)
                st = start[i:i + bs]
                if pert and pert[0] == "offset":
                    st = st + int(pert[1])
                x, ls = self.D.batch(fid[i:i + bs], st, self.W, self.f, self.agg, pert, gen)
                a = self.amp_in(ls, gains)
                out.append((self.m(x, a) if a is not None else self.m(x)).float().cpu().numpy())
        return np.concatenate(out)


def run_dupcheck(job, D, outdir):
    """A1e: zero-lag cosine similarity of every validation window (z-scored, 1,024 x 8) with
    every training window of the original split. Reference: the same statistic between windows
    of the same validation recording and between different validation recordings."""
    import torch
    d = Path(outdir) / job["id"]
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    split = np.array([f["split"] for f in D.meta["files"]])
    tr_fid, tr_st = windows_of(np.where(split == "train")[0], 1024, 1024)
    va_fid, va_st = windows_of(np.where(split == "val")[0], 1024, 1024)

    def unit(fid, st):
        x, _ = D.batch(fid, st, 1024, 1, "none")
        x = x.reshape(len(fid), -1)
        return (x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)).half()
    V = torch.cat([unit(va_fid[i:i + 4096], va_st[i:i + 4096]) for i in range(0, len(va_fid), 4096)])
    best = torch.full((len(va_fid),), -2.0, device=D.device)
    arg = torch.zeros(len(va_fid), dtype=torch.long, device=D.device)
    for i in range(0, len(tr_fid), 16384):
        T = unit(tr_fid[i:i + 16384], tr_st[i:i + 16384])
        for j in range(0, len(V), 8192):
            c = V[j:j + 8192] @ T.T
            mx, am = c.float().max(1)
            upd = mx > best[j:j + 8192]
            best[j:j + 8192] = torch.where(upd, mx, best[j:j + 8192])
            arg[j:j + 8192] = torch.where(upd, am + i, arg[j:j + 8192])
    best, arg = best.cpu().numpy(), arg.cpu().numpy()
    # reference: nearest other window of the same validation recording / of another one
    same, other = [], []
    for j in range(0, len(V), 244 * 8):
        blk = V[j:j + 244 * 8].float()
        c = blk @ V.float().T
        fv = torch.as_tensor(va_fid, device=D.device)
        fb = fv[j:j + 244 * 8]
        c[torch.arange(len(blk)), torch.arange(j, j + len(blk))] = -2
        sm = torch.where(fb[:, None] == fv[None, :], c, torch.full_like(c, -2)).max(1).values
        om = torch.where(fb[:, None] != fv[None, :], c, torch.full_like(c, -2)).max(1).values
        same.append(sm.cpu().numpy())
        other.append(om.cpu().numpy())
    same, other = np.concatenate(same), np.concatenate(other)
    q = [50, 90, 99, 99.9, 100]
    res = {"job": job, "val_windows": len(va_fid), "train_windows": len(tr_fid),
           "val_to_train_max_cos_percentiles": dict(zip(map(str, q), np.percentile(best, q))),
           "val_same_recording_max_cos_percentiles": dict(zip(map(str, q), np.percentile(same, q))),
           "val_other_recording_max_cos_percentiles": dict(zip(map(str, q), np.percentile(other, q))),
           "val_windows_cos_gt_0.99": int((best > 0.99).sum()),
           "val_windows_cos_gt_0.95": int((best > 0.95).sum()),
           "top10": [{"val_file": D.meta["files"][int(va_fid[k])]["path"], "val_start": int(va_st[k]),
                      "train_file": D.meta["files"][int(tr_fid[arg[k]])]["path"],
                      "train_start": int(tr_st[arg[k]]), "cos": float(best[k])}
                     for k in np.argsort(-best)[:10]],
           "seconds": time.time() - t0}
    np.savez_compressed(d / "dup.npz", best=best.astype(np.float32), arg=arg.astype(np.int32),
                        same=same.astype(np.float32), other=other.astype(np.float32))
    (d / "result.json").write_text(jdump(res))
    return res


def run_job(job, D, outdir, deadline):
    import torch
    import torch.nn as nn
    if job.get("kind") == "dupcheck":
        return run_dupcheck(job, D, outdir)
    d = Path(outdir) / job["id"]
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dev = D.device
    R = recipe_of(job)
    W, fac = job.get("window", 1024), job.get("factor", 4)
    L = W // fac if job.get("agg", "mean") != "none" else W
    tr_f, se_f, re_f = protocol_files(D.meta, job["protocol"], job.get("frac"), job.get("subset_seed"))
    tr_fid, tr_st = windows_of(tr_f, W, min(W, 1024))
    se_fid, se_st = windows_of(se_f, W, W)
    re_fid, re_st = windows_of(re_f, W, W)
    y_file = D.label.copy()
    rng = np.random.default_rng([SEL_SEED, 5, job["seed"]])
    ytr = y_file[tr_fid]
    if job.get("label_shuffle") == "recording":
        perm = y_file.copy()
        perm[tr_f] = rng.permutation(y_file[tr_f])
        ytr = perm[tr_fid]
    elif job.get("label_shuffle") == "window":
        ytr = rng.permutation(ytr)
    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    model = build_job_model(job, L).to(dev)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    # amplitude standardizer: training windows only (every 7th)
    st = None
    if job.get("amp"):
        idx = np.arange(0, len(tr_fid), 7)
        ls = []
        for i in range(0, len(idx), 2048):
            j = idx[i:i + 2048]
            ls.append(D.batch(tr_fid[j], tr_st[j], W, fac)[1])
        ls = torch.cat(ls)
        st = (ls.mean(0), ls.std(0).clamp_min(1e-6))
    ck = None
    if job.get("from_ckpt"):                        # evaluation only: reuse a finished checkpoint
        hits = [h for r in PREVIOUS for h in Path(r).glob(f"**/sp03f_runs/{job['from_ckpt']}/best.pt")]
        assert hits, f"checkpoint of {job['from_ckpt']} not found under {PREVIOUS}"
        ck = torch.load(hits[0], map_location=dev, weights_only=False)
        assert ck["job"]["model"] == job["model"] and ck["job"]["protocol"] == job["protocol"]
        model.load_state_dict(ck["model_state_dict"])
        if ck.get("amp_stats"):
            st = tuple(torch.tensor(v, device=dev) for v in ck["amp_stats"])
        R["epochs"] = 0
    ev = Evaluator(D, job, model, st, torch)
    sel_idx = np.unique(np.linspace(0, len(se_fid) - 1, min(SEL_CAP, len(se_fid))).astype(int))
    probe = np.unique(np.linspace(0, len(tr_fid) - 1, min(TRAIN_PROBE, len(tr_fid))).astype(int))
    counts = np.bincount(ytr, minlength=4).astype(float)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(len(ytr) / (4 * np.maximum(counts, 1)),
                                                   dtype=torch.float32, device=dev))
    if R["opt"] == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=R["lr"], weight_decay=R["wd"])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=R["lr"], weight_decay=R["wd"])
    ew = R["epoch_windows"] or len(tr_fid)
    steps_per_epoch = math.ceil(ew / R["batch"])
    total = steps_per_epoch * R["epochs"]
    warm = steps_per_epoch * R["warmup"]

    def lr_at(step):
        if R["sched"] == "const":
            return R["lr"]
        if step < warm:
            return R["lr"] * (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return R["lr"] * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p)))
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    order = np.random.default_rng([SEL_SEED, 6, job["seed"]])
    dgen = torch.Generator(device=dev).manual_seed(job["seed"])
    ytr_t = torch.as_tensor(ytr, device=dev)
    pool = np.array([], dtype=int)
    history, best, stale, step = [], (-1.0, 0, None), 0, 0
    if ck:
        best = (-1.0, ck["best_epoch"], ck["model_state_dict"])
    for epoch in range(1, R["epochs"] + 1):
        model.train()
        te, tl, tc, n = time.time(), 0.0, 0, 0
        while len(pool) < ew:
            pool = np.concatenate([pool, order.permutation(len(tr_fid))])
        ep, pool = pool[:ew], pool[ew:]
        for i in range(0, ew, R["batch"]):
            b = ep[i:i + R["batch"]]
            if job.get("noise_aug"):
                gen = dgen
                x, ls = _noisy_train_batch(D, tr_fid[b], tr_st[b], W, fac, job.get("agg", "mean"), gen)
            else:
                x, ls = D.batch(tr_fid[b], tr_st[b], W, fac, job.get("agg", "mean"))
            a = None
            if job.get("amp"):
                if job.get("gain_aug"):
                    ls = ls + (torch.rand(ls.shape, device=dev, generator=dgen) * 2 - 1) * math.log(1.5)
                a = (ls - st[0]) / st[1]
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                out = model(x, a) if a is not None else model(x)
                loss = crit(out.float(), ytr_t[torch.as_tensor(b, device=dev)])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if R["clip"]:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), R["clip"])
            scaler.step(opt)
            scaler.update()
            step += 1
            tl += loss.item() * len(b)
            tc += (out.argmax(1) == ytr_t[torch.as_tensor(b, device=dev)]).sum().item()
            n += len(b)
        lg = ev.logits(se_fid[sel_idx], se_st[sel_idx])
        m = metrics(cm_of(lg.argmax(1), y_file[se_fid[sel_idx]]))
        pl = ev.logits(tr_fid[probe], tr_st[probe])
        tp = float((pl.argmax(1) == ytr[probe]).mean())
        history.append({"epoch": epoch, "lr_end": lr_at(step - 1), "train_loss": tl / n,
                        "train_acc_running": tc / n, "train_probe_acc": tp,
                        "sel_macro_f1": m["macro_f1"], "sel_balanced_accuracy": m["balanced_accuracy"],
                        "sel_normal_recall": m["normal_recall"], "seconds": time.time() - te})
        print(f"[{job['id']}] ep{epoch} loss={tl / n:.4f} probe={tp:.4f} selF1={m['macro_f1']:.4f} "
              f"({time.time() - te:.0f}s)", flush=True)
        if m["macro_f1"] > best[0] + 1e-12:
            best, stale = (m["macro_f1"], epoch, copy.deepcopy(model.state_dict())), 0
        else:
            stale += 1
            if R["patience"] and stale >= R["patience"]:
                break
        if time.time() > deadline + 1800:                  # hard stop: never overrun the session
            (d / "aborted.json").write_text(jdump({"aborted_at_epoch": epoch, "history": history}))
            return None                                    # no result.json: re-run next session
    model.load_state_dict(best[2])
    torch.save({"model_state_dict": best[2], "job": job, "best_epoch": best[1],
                "amp_stats": [s.tolist() for s in st] if st else None}, d / "best.pt")
    res = {"job": job, "recipe": R, "params": n_params, "L": L, "best_epoch": best[1],
           "best_sel_macro_f1": best[0], "epochs_run": len([h for h in history if "epoch" in h]),
           "train_files": int(len(tr_f)), "select_files": int(len(se_f)),
           "report_files": int(len(re_f)), "train_windows": int(len(tr_fid)),
           "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
           "torch": torch.__version__}
    if ck:
        res["evaluated_from"] = {"job": job["from_ckpt"], "path": str(hits[0])}
    preds = {}
    for part, (fid, stt) in {"sel": (se_fid, se_st), "report": (re_fid, re_st)}.items():
        lg = ev.logits(fid, stt)
        y = y_file[fid]
        p = lg.argmax(1)
        preds[f"{part}_logits"] = lg.astype(np.float16)
        preds[f"{part}_y"], preds[f"{part}_fid"] = y.astype(np.int8), fid.astype(np.int16)
        res[part] = {**metrics(cm_of(p, y)), **recording_metrics(p, y, fid)}
    res["train_seconds"] = time.time() - t0
    if job.get("robust"):
        res["robust"], rp = robustness(ev, re_fid, re_st, y_file[re_fid], preds["report_logits"],
                                       W, job.get("amp", 0))
        preds.update(rp)
    if job.get("quant"):
        res["quant"] = quant_eval(model, ev, tr_fid, tr_st, re_fid, re_st, y_file[re_fid],
                                  job["quant"], torch)
    res["total_seconds"] = time.time() - t0
    (d / "history.json").write_text(jdump(history))
    np.savez_compressed(d / "preds.npz", **preds)
    (d / "result.json").write_text(jdump(res))              # written last = job done
    return res


def _noisy_train_batch(D, fid, start, W, fac, agg, gen):
    """SP03 noise augmentation: p = 0.5 per window, SNR ~ U(0, 30) dB per channel."""
    import torch
    dev = D.device
    f = torch.as_tensor(fid, device=dev, dtype=torch.long)
    s = torch.as_tensor(start, device=dev, dtype=torch.long)
    x = D.sig[(f * ROWS + s)[:, None] + torch.arange(W, device=dev)[None, :]].float()
    z, sd = _zscore(x, D.fstd[f])
    B = z.shape[0]
    snr = torch.rand(B, 1, NCH, device=dev, generator=gen) * 30.0
    on = (torch.rand(B, 1, 1, device=dev, generator=gen) < 0.5).float()
    z = z + on * 10 ** (-snr / 20) * torch.randn(z.shape, device=dev, generator=gen)
    z2, sd2 = _zscore(z, torch.ones_like(sd))
    return _aggregate(z2, fac, agg), torch.log(sd * sd2 + EPS)


def _short(m):
    keys = ("accuracy", "balanced_accuracy", "macro_f1", "normal_recall", "false_alarm_rate",
            "fault_recall", "missed_fault_rate", "recall")
    return {k: m[k] for k in keys}


def robustness(ev, fid, st, y, clean_logits, W, amp):
    clean = clean_logits.argmax(1)
    scen = ([("white", s) for s in SNRS] + [("pink", 10), ("pink", 0), ("impulse", 10),
                                            ("impulse", 0)]
            + [("drop", (c,)) for c in range(NCH)] + [("drop", (2, 5)), ("clip", 0.5), ("clip", 0.25)]
            + [("offset", W // 8), ("offset", W // 4), ("offset", W // 2)]
            + [("circ", W // 8), ("circ", W // 4), ("circ", W // 2)])
    out, preds = {}, {}
    for sc in scen:
        name = f"{sc[0]}_{'-'.join(map(str, sc[1])) if isinstance(sc[1], tuple) else sc[1]}"
        if sc[0] == "offset":                                     # only windows that fit
            ok = st + sc[1] + W <= ROWS
            p = np.full(len(fid), -1)
            p[ok] = ev.logits(fid[ok], st[ok], sc).argmax(1)
            m = _short(metrics(cm_of(p[ok], y[ok])))
            m["consistency_with_clean"] = float((p[ok] == clean[ok]).mean())
        else:
            p = ev.logits(fid, st, sc).argmax(1)
            m = _short(metrics(cm_of(p, y)))
            m["consistency_with_clean"] = float((p == clean).mean())
        out[name] = m
        preds[f"rob_{name}"] = p.astype(np.int8)
    if amp:
        gains = [(f"global_x{g}", np.full(NCH, g)) for g in (0.5, 0.8, 1.25, 2.0)]
        for r in (1.25, 1.5):
            for k in range(3):
                g = np.exp(np.random.default_rng([SEL_SEED, 7, int(r * 100), k]).uniform(
                    -np.log(r), np.log(r), NCH))
                gains.append((f"logu_r{r}_d{k}", g))
        gains += [(k, np.asarray(v, float)) for k, v in CALIBRATION.items()]
        for name, g in gains:
            p = ev.logits(fid, st, gains=g.astype(np.float32)).argmax(1)
            out[f"gain_{name}"] = {**_short(metrics(cm_of(p, y))), "gains": g.tolist()}
            preds[f"rob_gain_{name}"] = p.astype(np.int8)
    return out, preds


# =========================================================================== PTQ
def quant_eval(model, ev, tr_fid, tr_st, fid, st, y, bits_list, torch):
    """Fake-quant PTQ: per-output-channel symmetric weights, per-tensor symmetric activations
    at every Linear / Conv1d / attention input (99.99th-percentile calibration on 2,048 training
    windows); LayerNorm, softmax, GELU and pooling stay in float."""
    import torch.nn as nn
    res = {}
    calib = np.linspace(0, len(tr_fid) - 1, 2048).astype(int)
    targets = [m for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv1d, nn.MultiheadAttention))]
    for bits in bits_list:
        q = copy.deepcopy(model).float().eval()
        qmax = 2 ** (bits - 1) - 1
        qt = [m for m in q.modules() if isinstance(m, (nn.Linear, nn.Conv1d, nn.MultiheadAttention))]
        with torch.no_grad():
            for m in qt:
                for pn in ("weight", "in_proj_weight"):
                    w = getattr(m, pn, None)
                    if w is None:
                        continue
                    s = w.abs().flatten(1).amax(1).clamp_min(1e-12) / qmax
                    shape = (-1,) + (1,) * (w.dim() - 1)
                    w.copy_(torch.round(w / s.view(shape)).clamp(-qmax, qmax) * s.view(shape))
        amax, hooks = {}, []

        def obs(mod, inp):
            v = inp[0].detach().float().abs().flatten()
            v = v[torch.randperm(len(v), device=v.device)[:200000]]
            amax[id(mod)] = max(amax.get(id(mod), 0.0), float(torch.quantile(v, 0.9999)))
        for m in qt:
            hooks.append(m.register_forward_pre_hook(obs))
        ev2 = Evaluator(ev.D, ev.job, q, ev.st, torch)
        ev2.logits(tr_fid[calib], tr_st[calib])
        for h in hooks:
            h.remove()

        def fq(mod, inp):                                  # every tensor input (q, k, v too)
            s = max(amax[id(mod)], 1e-12) / qmax
            return tuple(torch.round(t / s).clamp(-qmax, qmax) * s if torch.is_tensor(t)
                         and t.is_floating_point() else t for t in inp)
        for m in qt:
            m.register_forward_pre_hook(fq)
        p = ev2.logits(fid, st).argmax(1)
        res[f"int{bits}"] = _short(metrics(cm_of(p, y)))
    return res


# =========================================================================== runner
def done_ids(out, extra_roots):
    ids = {p.parent.name for p in Path(out).glob("*/result.json")}
    for r in extra_roots:
        ids |= {p.parent.name for p in Path(r).glob("**/sp03f_runs/*/result.json")}
    return ids


def cmd_worker(args):
    import torch
    jobs = json.loads(Path(args.jobs).read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    D = GData(args.cache, dev)
    print(f"[worker {args.worker}] data on {dev} in {time.time() - t0:.0f}s", flush=True)
    out = Path(args.out)
    claims = out / "_claims"
    claims.mkdir(parents=True, exist_ok=True)
    deadline = float(args.deadline)
    if args.previous:
        PREVIOUS.append(args.previous)
    prev = done_ids(out, [args.previous] if args.previous else [])
    for job in jobs:
        if job["id"] in prev:
            continue
        if time.time() > deadline:
            print(f"[worker {args.worker}] deadline reached; not claiming more jobs", flush=True)
            break
        try:
            fd = os.open(claims / job["id"], os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            continue
        tj = time.time()
        try:
            run_job(job, D, out, deadline)
            print(f"[worker {args.worker}] DONE {job['id']} {time.time() - tj:.0f}s", flush=True)
        except Exception:
            import traceback
            (out / f"FAILED_{job['id']}.txt").write_text(traceback.format_exc())
            print(f"[worker {args.worker}] FAILED {job['id']}\n{traceback.format_exc()}", flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def cmd_run(args):
    import subprocess
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(args.cache) / "meta.json", out / "cache_meta.json")
    try:
        import torch
        ngpu = torch.cuda.device_count()
    except Exception:
        ngpu = 0
    nw = max(1, ngpu)
    deadline = time.time() + args.hours * 3600
    procs = []
    for w in range(nw):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(w) if ngpu else "")
        log = open(out / f"worker{w}.log", "w")
        procs.append((subprocess.Popen([sys.executable, "-m", "tools.research.sp03f_harness", "worker",
                                        "--jobs", args.jobs, "--cache", args.cache, "--out", str(out),
                                        "--worker", str(w), "--deadline", str(deadline),
                                        "--previous", args.previous or ""],
                                       env=env, stdout=log, stderr=subprocess.STDOUT), log))
    for p, log in procs:
        p.wait()
        log.close()
    jobs = json.loads(Path(args.jobs).read_text())
    done = done_ids(out, [args.previous] if args.previous else [])
    summary = {"jobs": len(jobs), "done_total": len([j for j in jobs if j["id"] in done]),
               "done_this_session": sorted(p.parent.name for p in out.glob("*/result.json")),
               "failed": sorted(p.name[7:-4] for p in out.glob("FAILED_*.txt")),
               "remaining": [j["id"] for j in jobs if j["id"] not in done],
               "wall_seconds": time.time() - (deadline - args.hours * 3600), "gpus": ngpu}
    (out / "run_summary.json").write_text(jdump(summary))
    print(jdump({k: (v if not isinstance(v, list) else len(v)) for k, v in summary.items()}))


def cmd_parity(args):
    """Tokens from the cache vs. the project pipeline for every cached recording (CPU)."""
    import torch
    from tools.research.sp02_amplitude import window_arrays
    from src.config import DATA_RAW_DIR
    D = GData(args.cache, torch.device("cpu"))
    worst, worst_sig = 0.0, 0.0
    for i, f in enumerate(D.meta["files"][:args.n]):
        wins, sigma, tok = window_arrays(str(Path(args.raw_dir or DATA_RAW_DIR) / f["path"]))
        fid, st = windows_of(np.array([i]), 1024, 1024)
        x, ls = D.batch(fid, st, 1024, 4)
        worst = max(worst, float(np.abs(x.numpy() - tok).max()))
        worst_sig = max(worst_sig, float(np.abs(np.exp(ls.numpy()) / sigma - 1).max()))
    res = {"files": min(args.n, len(D.meta["files"])), "max_abs_token_diff": worst,
           "max_rel_sigma_diff": worst_sig}
    print(jdump(res))
    if args.out:
        Path(args.out).write_text(jdump(res))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cache")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-files", type=int, default=0)
    for name in ("run", "worker"):
        p = sub.add_parser(name)
        p.add_argument("--jobs", required=True)
        p.add_argument("--cache", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--previous", default="")
        if name == "run":
            p.add_argument("--hours", type=float, default=10.0)
        else:
            p.add_argument("--worker", type=int, default=0)
            p.add_argument("--deadline", required=True)
    p = sub.add_parser("parity")
    p.add_argument("--cache", required=True)
    p.add_argument("--raw-dir", default="")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--out", default="")
    a = ap.parse_args()
    {"cache": cmd_cache, "run": cmd_run, "worker": cmd_worker, "parity": cmd_parity}[a.cmd](a)


if __name__ == "__main__":
    main()
