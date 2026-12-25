"""SP03 follow-up, Phase A2/A3: independent re-evaluation of SP03 checkpoints + inference-only
negative controls (local CPU, no training, validation split only).

The validation tokens are rebuilt from the 195 raw validation CSVs with the project's main data
path (src.data.make_dataloaders.build_X_y_from_file_index, aggregation_factor=4), not with the
SP03 cache code. The SP03 best.pt checkpoints are evaluated in eval() mode and their predictions
are compared window by window with the stored SP03 predictions.

Negative controls (expected outcome in brackets):
  zeros / constant / gaussian input  [one class for every window -> balanced acc ~25%]
  untrained models, 3 init seeds     [~25% balanced accuracy]
  per-window label shuffle of the
  stored predictions                 [~25%: metric code does not reward chance]
Perturbations (out-of-distribution, interpret cautiously):
  time reversal, circular shift by half a window, block shuffle (8 / 32 blocks), channel
  permutation, single-channel masking (each channel set to 0)

Usage:  python -m tools.research.sp03f_reeval [--stride 1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from tools.research.sp03f_audit import CLASSES, OUT, SP03, cm_of, jdump, metrics

CKPTS = {"T1_s42": "r1/T1_random_s42", "N1_s42": "r1/N1_random_s42", "T1_s1": "r2/T1_random_s1",
         "N1_s1": "r2/N1_random_s1", "T2amp_s42": "r1/T2_random_s42"}
CACHE = OUT.parent / "local_cache" / "val_tokens_seq256.npz"


def build_val_tokens():
    if CACHE.exists():
        z = np.load(CACHE)
        return z["X"], z["y"], z["fid"], z["sigma"]
    from src.config import DATA_RAW_DIR
    from src.data.make_dataloaders import build_X_y_from_file_index
    from tools.research.sp02_amplitude import split_index
    _, va, _ = split_index(DATA_RAW_DIR)
    Xs, ys, fids = [], [], []
    for i in range(len(va)):
        X, y, kept, dropped, _ = build_X_y_from_file_index(va.iloc[[i]], 1024, 1024,
                                                           aggregation_factor=4)
        assert kept == 1 and dropped == 0
        Xs.append(X)
        ys.append(y)
        fids.append(np.full(len(y), i))
    X, y, fid = np.concatenate(Xs), np.concatenate(ys), np.concatenate(fids)
    # amplitude side input for the T2 (SP02) family: population sigma of the raw window
    from tools.research.sp02_amplitude import window_arrays
    sig = np.concatenate([window_arrays(p)[1] for p in va["filepath"]])
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, X=X.astype(np.float32), y=y, fid=fid, sigma=sig)
    return X, y, fid, sig


def load_model(job_dir):
    import torch
    from tools.research.sp03_benchmark import build_model
    ck = torch.load(SP03 / "runs" / job_dir / "best.pt", map_location="cpu", weights_only=False)
    m = build_model(ck["family"])
    m.load_state_dict(ck["model_state_dict"])
    m.eval()
    m._family = ck["family"]
    m._stats = ck.get("amp_stats")
    return m


def logits(model, X, sig=None, bs=1024):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.ascontiguousarray(X[i:i + bs], dtype=np.float32))
            if model._family in ("T2", "T3a", "T3b", "T3c"):
                ls = np.log(sig[i:i + bs].astype(np.float64) + 1e-8)
                if model._family == "T3c":
                    ls = ls - ls.mean(1, keepdims=True)
                z = (ls - np.asarray(model._stats[0])) / np.asarray(model._stats[1])
                out.append(model(xb, torch.from_numpy(z.astype(np.float32))).numpy())
            else:
                out.append(model(xb).numpy())
    return np.concatenate(out)


def summ(pred, y):
    m = metrics(cm_of(pred, y))
    return {"balanced_accuracy": m["balanced_accuracy"], "accuracy": m["accuracy"],
            "normal_recall": m["recall"][0], "false_alarm_rate": m["false_alarm_rate"],
            "fault_recall": m["fault_recall"], "pred_class_share":
            (np.bincount(pred, minlength=4) / len(pred)).round(4).tolist()}


def perturb(X, kind, rng):
    if kind == "time_reverse":
        return X[:, ::-1, :]
    if kind == "circular_shift_half":
        return np.roll(X, X.shape[1] // 2, axis=1)
    if kind.startswith("block_shuffle_"):
        k = int(kind.rsplit("_", 1)[1])
        B = X.reshape(len(X), k, -1, X.shape[2])
        return B[:, rng.permutation(k)].reshape(X.shape)
    if kind == "channel_permute":
        return X[:, :, rng.permutation(X.shape[2])]
    if kind.startswith("mask_c"):
        Y = X.copy()
        Y[:, :, int(kind[6:])] = 0.0
        return Y
    raise ValueError(kind)


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=4, help="window subsample for perturbations")
    a = ap.parse_args()
    torch.set_num_threads(8)
    t0 = time.time()
    X, y, fid, sig = build_val_tokens()
    print(f"[reeval] val tokens {X.shape} in {time.time() - t0:.0f}s", flush=True)
    res = {"val_tokens": {"shape": list(X.shape), "sha256": hashlib.sha256(
        np.ascontiguousarray(X).tobytes()).hexdigest(), "class_windows": np.bincount(y).tolist()}}
    # ---- A2: re-evaluate checkpoints, compare with the stored SP03 predictions
    res["reeval"] = {}
    models = {}
    for name, jd in CKPTS.items():
        m = load_model(jd)
        models[name] = m
        lg = logits(m, X, sig)
        P = np.load(SP03 / "runs" / jd / "preds.npz")
        same_order = bool(np.array_equal(P["sel_y"], y) and np.array_equal(P["sel_fid"], fid))
        agree = float((lg.argmax(1) == P["sel_logits"].argmax(1)).mean())
        res["reeval"][name] = {"job": jd, "family": m._family, "same_window_order": same_order,
                               "pred_agreement_with_stored": agree,
                               "max_abs_logit_diff": float(np.abs(lg - P["sel_logits"]).max()),
                               **summ(lg.argmax(1), y)}
        print(f"[reeval] {name}: agree={agree:.6f} bal={res['reeval'][name]['balanced_accuracy']:.4f}",
              flush=True)
    # ---- A3: negative controls
    rng = np.random.default_rng(20261225)
    sub = np.arange(0, len(X), a.stride)
    Xs, ys, ss = X[sub], y[sub], sig[sub]
    nc = {}
    probes = {"zeros": np.zeros_like(Xs), "constant_1": np.ones_like(Xs),
              "gaussian": rng.standard_normal(Xs.shape).astype(np.float32)}
    for name, m in models.items():
        nc[name] = {k: summ(logits(m, v, ss).argmax(1), ys) for k, v in probes.items()}
    from tools.research.sp03_benchmark import build_model
    for fam in ("T1", "N1"):
        for s in (0, 1, 2):
            torch.manual_seed(s)
            m = build_model(fam).eval()
            m._family = fam
            nc[f"untrained_{fam}_init{s}"] = summ(logits(m, Xs).argmax(1), ys)
    P = np.load(SP03 / "runs" / CKPTS["N1_s42"] / "preds.npz")
    nc["stored_N1_preds_vs_shuffled_labels"] = summ(P["sel_logits"].argmax(1), rng.permutation(y))
    res["negative_controls"] = nc
    # ---- D3 (cheap part): temporal / channel perturbations
    kinds = (["time_reverse", "circular_shift_half", "block_shuffle_8", "block_shuffle_32",
              "channel_permute"] + [f"mask_c{c}" for c in range(8)])
    pt = {}
    for name in ("T1_s42", "N1_s42", "T2amp_s42"):
        m = models[name]
        base = logits(m, Xs, ss).argmax(1)
        pt[name] = {"clean": summ(base, ys)}
        for k in kinds:
            p = logits(m, perturb(Xs, k, np.random.default_rng([20261225, kinds.index(k)])),
                       ss).argmax(1)
            pt[name][k] = {**summ(p, ys), "changed_vs_clean": float((p != base).mean())}
        print(f"[reeval] perturbations {name} done", flush=True)
    res["perturbations"] = {"window_stride": a.stride, "windows": int(len(sub)), "results": pt,
                            "caveat": "perturbed windows are out of distribution; a drop shows "
                                      "sensitivity, not which feature the model uses"}
    res["seconds"] = time.time() - t0
    (OUT / "reeval_negative_controls.json").write_text(jdump(res))
    print(jdump({k: res[k] for k in ("val_tokens", "reeval")}))


if __name__ == "__main__":
    main()
