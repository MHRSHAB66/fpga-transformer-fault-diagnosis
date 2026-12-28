"""SP02 -- amplitude-aware Transformer: per-window channel sigma as a head side-input.

The deployed model sees per-window, per-channel z-scored tokens, so the absolute
vibration level of a window is removed before the Transformer. SP02 measures
whether giving that level back -- the 8 per-channel standard deviations of the raw
1024-sample window, the same statistic the z-score already computes -- helps, and
what it costs in gain robustness.

Nothing deployed is touched: the deployed checkpoint, scales, HLS sources, golden
vectors and bitstreams are not read or written. Both models here are trained from
scratch on Kaggle and stored as new research artifacts. The test split is listed
only to assert that it is disjoint; it is never loaded.

Stages
  stage1  (Kaggle CPU)  per-window sigma + SP01 spectral features (all train/val
          windows), fixed lightweight probes (logistic regression, histogram GBDT),
          train -> validation, file-level bootstrap.
  stage2  (Kaggle GPU)  matched training of
            A  control: TransformerBaseline, SEQ=256, d=32, 4 heads, FFN 64, 1 layer
            B  amplitude-aware: identical encoder; head input = [LayerNorm(pooled), z_amp]
               with z_amp = (log(sigma + eps) - mu_train) / sd_train. The first head
               Linear grows 32x16 -> 40x16 (+128 weights); its amplitude columns start
               at zero, so B equals A at initialization.
          Same seed, data order (dedicated shuffle generator), optimizer (Adam 1e-3,
          constant), budget (30 epochs, patience 6) and selection (best validation
          macro-F1) as the deployed SEQ=256 "scratch" run. Validation evaluation,
          paired file bootstrap, per-file evidence and a synthetic gain study.
  verify  (local, light) tokens/sigma built here == build_X_y_from_file_index.
  report  (local, light) figures and tables from the downloaded Kaggle outputs.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SEED = 42
WINDOW = 1024
FACTOR = 4
SEQ = WINDOW // FACTOR
AMP_EPS = 1e-8                       # = src.config.EPSILON
PROBE_STRIDE = 8                     # SP01 protocol: every 8th train window
N_BOOT = 2000
CLASS_NAMES = ["normal", "imbalance", "misalignment", "bearing_fault"]
EPOCHS, PATIENCE, BATCH, LR = 30, 6, 64, 1e-3
MODEL_CFG = dict(input_dim=8, seq_len=SEQ, num_classes=4, d_model=32, nhead=4,
                 num_layers=1, dim_feedforward=64, dropout=0.1)
GLOBAL_GAINS = [0.5, 0.63, 0.8, 0.9, 1.0, 1.1, 1.25, 1.6, 2.0]
SPREADS = [0.1, 0.25, 0.5]           # per-channel gain ~ exp(U(-ln(1+s), ln(1+s)))
N_DRAWS = 5


def jdump(obj) -> str:
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o).__name__)
    return json.dumps(obj, default=conv, indent=1)


# --------------------------------------------------------------------------- data
def split_index(raw_dir):
    from src.config import LABEL_MAP
    from src.data.load_data import build_file_index
    from src.data.make_dataloaders import split_file_index
    idx = build_file_index(Path(raw_dir))
    idx = idx[idx["label"].isin(LABEL_MAP.keys())].copy()
    return split_file_index(idx)


def _limit(df, n):
    """Debug only: first n files per class (0 = all). Recorded in the results."""
    return df if not n else df.groupby("label", group_keys=False).head(n).reset_index(drop=True)


def window_arrays(path):
    """Raw windows, per-channel sigma and SEQ=256 tokens, exactly as build_X_y_from_file_index.

    sigma is the population standard deviation of the float32 window, i.e. the same
    statistic normalize_windows_array divides by (and the on-chip core's sqrt(Q/1024)).
    """
    from src.data.load_data import load_one_csv
    from src.data.prepare_dataset import (create_windows_from_dataframe,
                                          normalize_windows_array, preprocess_dataframe)
    from src.data.token_aggregation import aggregate_mean_float
    df = preprocess_dataframe(load_one_csv(path))
    if df is None:
        return None
    values = df.to_numpy(copy=True).astype(np.float32, copy=False)
    wins = np.asarray(create_windows_from_dataframe(values, window_size=WINDOW, stride=WINDOW),
                      dtype=np.float32)
    sigma = wins.std(axis=1)
    tokens = aggregate_mean_float(normalize_windows_array(wins), FACTOR, output_dtype=np.float32)
    return wins, sigma.astype(np.float32), tokens


def tokens_from_raw(wins):
    from src.data.prepare_dataset import normalize_windows_array
    from src.data.token_aggregation import aggregate_mean_float
    return aggregate_mean_float(normalize_windows_array(wins), FACTOR, output_dtype=np.float32)


def amp_feature(sigma, kind):
    sigma = np.asarray(sigma, dtype=np.float64)
    return np.log(sigma + AMP_EPS) if kind == "log" else sigma


def fit_standardizer(f):
    mu = f.mean(axis=0)
    sd = f.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


# --------------------------------------------------------------------------- metrics
def per_file_cm(pred, y, fid, nfiles):
    cm = np.zeros((nfiles, 4, 4), dtype=np.int64)
    np.add.at(cm, (fid, y, pred), 1)
    return cm


def metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm).astype(float)
    rec = tp / np.maximum(cm.sum(1), 1)
    prec = tp / np.maximum(cm.sum(0), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    actual_normal = cm[0].sum()
    actual_fault = cm[1:].sum()
    return {"accuracy": float(tp.sum() / max(cm.sum(), 1)),
            "balanced_accuracy": float(rec.mean()), "macro_f1": float(f1.mean()),
            "precision": prec.tolist(), "recall": rec.tolist(), "f1": f1.tolist(),
            "normal_recall": float(rec[0]),
            "false_alarm_rate": float(cm[0, 1:].sum() / max(actual_normal, 1)),
            "fault_recall": float(cm[1:, 1:].sum() / max(actual_fault, 1)),
            "missed_fault_rate": float(cm[1:, 0].sum() / max(actual_fault, 1)),
            "confusion": cm.tolist(), "windows": int(cm.sum())}


BOOT_KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "normal_recall", "false_alarm_rate",
             "fault_recall"]


def boot_indices(file_labels, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    groups = [np.where(file_labels == k)[0] for k in range(4)]
    return [np.concatenate([rng.choice(g, len(g)) for g in groups]) for _ in range(n)]


def boot_ci(cm_files, idx):
    vals = {k: [] for k in BOOT_KEYS}
    for b in idx:
        m = metrics_from_cm(cm_files[b].sum(0))
        for k in BOOT_KEYS:
            vals[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            for k, v in vals.items()}


def boot_diff(cm_a, cm_b, idx):
    """Paired (same resampled files) difference b - a."""
    out = {}
    for k in BOOT_KEYS:
        d = [metrics_from_cm(cm_b[b].sum(0))[k] - metrics_from_cm(cm_a[b].sum(0))[k]
             for b in idx]
        out[k] = {"point": metrics_from_cm(cm_b.sum(0))[k] - metrics_from_cm(cm_a.sum(0))[k],
                  "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                  "p_le_0": float(np.mean(np.asarray(d) <= 0))}
    return out


def weighted_auc(score, positive, y):
    """Class-balanced AUC: positives = normal; the 3 fault classes weighted equally."""
    from sklearn.metrics import roc_auc_score
    w = np.zeros(len(y))
    for k in range(4):
        n_k = max(np.sum(y == k), 1)
        w[y == k] = 1.0 / n_k if k == 0 else 1.0 / (3 * n_k)
    return float(roc_auc_score(positive, score, sample_weight=w))


# --------------------------------------------------------------------------- stage 1
def _s1_init():
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass


def _s1_file(job):
    from tools.research.sp01_aggregation_spectrum import DF, FS2, psd
    path, label = job
    out = window_arrays(path)
    if out is None:
        return {"path": path, "error": "dropped"}
    _, sigma, tokens = out
    C = tokens.astype(np.float64)
    W = C.shape[0]
    P = psd(C, FS2)
    bands = P[:, :128, :].reshape(W, 16, 8, -1).sum(axis=2) * DF
    spec = np.log10(np.concatenate([bands, np.mean(C * C, axis=1)[:, None, :]], axis=1) + 1e-12)
    return {"path": path, "label": label, "sigma": sigma, "spec": spec.astype(np.float32)}


def _collect(df, workers):
    from src.config import LABEL_MAP
    jobs = [(str(p), l) for p, l in zip(df["filepath"], df["label"])]
    with Pool(workers, initializer=_s1_init, maxtasksperchild=40) as pool:
        res = list(pool.imap(_s1_file, jobs, chunksize=2))
    bad = [r["path"] for r in res if "error" in r]
    res = [r for r in res if "error" not in r]
    sig = np.concatenate([r["sigma"] for r in res])
    spec = np.concatenate([r["spec"] for r in res])
    fid = np.concatenate([np.full(len(r["sigma"]), i) for i, r in enumerate(res)])
    win_in_file = np.concatenate([np.arange(len(r["sigma"])) for r in res])
    labels = np.array([LABEL_MAP[r["label"]] for r in res])
    return {"sigma": sig, "spec": spec, "fid": fid, "wif": win_in_file, "file_labels": labels,
            "y": labels[fid], "paths": [r["path"] for r in res], "dropped": bad}


def feature_sets(S):
    n = len(S["y"])
    spec = S["spec"].reshape(n, -1)
    return {"amp_sigma": S["sigma"].astype(np.float64),
            "amp_logsigma": amp_feature(S["sigma"], "log"),
            "spectral": spec.astype(np.float64),
            "spectral+amp_logsigma": np.concatenate([spec, amp_feature(S["sigma"], "log")], 1),
            "spectral+amp_sigma": np.concatenate([spec, S["sigma"]], 1)}


def make_clf(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "logreg":   # scaler is fitted on the training windows only
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=5000))
    return HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)


def cmd_stage1(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tr, va, te = split_index(args.raw_dir)
    assert not set(te["filepath"]) & (set(tr["filepath"]) | set(va["filepath"]))
    tr, va = _limit(tr, args.max_files), _limit(va, args.max_files)
    T = _collect(tr, args.workers)
    V = _collect(va, args.workers)
    print(f"[stage1] features {time.time() - t0:.0f}s train={len(T['y'])} val={len(V['y'])}",
          flush=True)
    sel = T["wif"] % PROBE_STRIDE == 0
    FT, FV = feature_sets(T), feature_sets(V)
    nV = len(V["file_labels"])
    idx = boot_indices(V["file_labels"])
    sub = V["wif"] % PROBE_STRIDE == 0
    res = {"debug_max_files_per_class": args.max_files,
           "coverage": {"train_files": len(T["file_labels"]), "val_files": nV,
                        "train_windows": int(len(T["y"])), "val_windows": int(len(V["y"])),
                        "train_probe_windows": int(sel.sum()),
                        "train_files_per_class": np.bincount(T["file_labels"], minlength=4),
                        "val_files_per_class": np.bincount(V["file_labels"], minlength=4),
                        "dropped": T["dropped"] + V["dropped"],
                        "test_files_listed_not_loaded": len(te)},
           "models": {}, "paired": {}}
    preds, cms = {}, {}
    for clf_kind in ("logreg", "hgb"):
        for fs in FT:
            clf = make_clf(clf_kind)
            clf.fit(FT[fs][sel], T["y"][sel])
            pred = clf.predict(FV[fs])
            key = f"{clf_kind}:{fs}"
            preds[key] = pred.astype(np.int8)
            cm = per_file_cm(pred, V["y"], V["fid"], nV)
            cms[key] = cm
            m = metrics_from_cm(cm.sum(0))
            m["ci"] = boot_ci(cm, idx)
            m["sp01_subset_every_8th_val_window"] = metrics_from_cm(
                per_file_cm(pred[sub], V["y"][sub], V["fid"][sub], nV).sum(0))
            m["normal_files"] = [{"file": V["paths"][i], "windows": int(cm[i].sum()),
                                  "recall": float(cm[i, 0, 0] / max(cm[i, 0].sum(), 1)),
                                  "predicted": cm[i, 0].tolist()}
                                 for i in np.where(V["file_labels"] == 0)[0]]
            res["models"][key] = m
            print(f"[stage1] {key}: bal={m['balanced_accuracy']:.4f} "
                  f"nrec={m['normal_recall']:.4f} far={m['false_alarm_rate']:.4f}", flush=True)
    for clf_kind in ("logreg", "hgb"):
        for a, b in (("spectral", "spectral+amp_logsigma"), ("spectral", "spectral+amp_sigma"),
                     ("amp_sigma", "amp_logsigma")):
            res["paired"][f"{clf_kind}:{b} - {a}"] = boot_diff(
                cms[f"{clf_kind}:{a}"], cms[f"{clf_kind}:{b}"], idx)
    # per-channel amplitude statistics and normal-vs-fault AUCs (class-balanced)
    ch = {}
    for name, S in (("train", T), ("val", V)):
        ls = amp_feature(S["sigma"], "log")
        ch[name] = {
            "median_sigma_per_class": [np.median(S["sigma"][S["y"] == k], 0) for k in range(4)],
            "auc_normal_vs_fault_logsigma": [weighted_auc(-ls[:, c], (S["y"] == 0).astype(int),
                                                          S["y"]) for c in range(8)]}
    res["channels"] = ch
    res["seconds"] = time.time() - t0
    (out / "stage1_results.json").write_text(jdump(res))
    np.savez_compressed(out / "stage1_val_predictions.npz", y=V["y"], fid=V["fid"],
                        file_labels=V["file_labels"], **{k.replace(":", "__"): v
                                                         for k, v in preds.items()})
    np.savez_compressed(out / "stage1_sigma.npz", train_sigma=T["sigma"], train_y=T["y"],
                        train_fid=T["fid"], val_sigma=V["sigma"], val_y=V["y"], val_fid=V["fid"])
    (out / "stage1_val_paths.json").write_text(jdump(V["paths"]))
    print(f"[stage1] done {res['seconds']:.0f}s", flush=True)


# --------------------------------------------------------------------------- models
def build_models():
    import torch
    import torch.nn as nn
    from src.models.transformer_baseline import TransformerBaseline

    class AmplitudeAwareTransformer(TransformerBaseline):
        """TransformerBaseline whose head also sees n_amp standardized amplitude features.

        head: LayerNorm(pooled) || z_amp -> Linear(d+n_amp, d/2) -> GELU -> Dropout -> Linear.
        Built from an initialized TransformerBaseline: the encoder, LayerNorm, bias and the
        last Linear keep their values, the pooled columns of the first Linear are copied and
        the amplitude columns are zero, so at initialization B(x, z) == A(x) for every z.
        """

        def __init__(self, n_amp=8, **kw):
            super().__init__(**kw)
            ln, fc1, act, drop, fc2 = self.classifier
            new = nn.Linear(fc1.in_features + n_amp, fc1.out_features)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :fc1.in_features].copy_(fc1.weight)
                new.bias.copy_(fc1.bias)
            self.classifier = nn.Sequential(ln, new, act, drop, fc2)
            self.n_amp = n_amp

        def pooled(self, x):
            x = self.input_projection(x)
            x = self.positional_encoding(x)
            for layer in self.encoder_layers:
                x = layer(x)
            return x.mean(dim=1)

        def head(self, h, amp):
            ln, fc1, act, drop, fc2 = self.classifier
            return fc2(drop(act(fc1(torch.cat([ln(h), amp], dim=-1)))))

        def forward(self, x, amp):
            return self.head(self.pooled(x), amp)

    return TransformerBaseline, AmplitudeAwareTransformer


def op_counts(n_amp=0, L=SEQ, d=32, ff=64, cin=8, hidden=16, ncls=4, heads=4):
    """Multiply-accumulates per window (analytic; softmax/LN/GELU counted separately)."""
    mac = {"input_projection": L * cin * d, "qkv": 3 * L * d * d, "scores": L * L * d,
           "attn_x_v": L * L * d, "out_projection": L * d * d, "ffn": 2 * L * d * ff,
           "head": (d + n_amp) * hidden + hidden * ncls}
    other = {"softmax_exp": heads * L * L, "layernorm_elems": 2 * L * d + d,
             "gelu": L * ff + hidden, "pool_adds": L * d,
             "amp_log": n_amp, "amp_affine": n_amp}
    return {"mac": mac, "mac_total": int(sum(mac.values())), "other": other}


def _seed_all():
    import random
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _logits(model, X, Z, device, amp, bs=1024):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            x = torch.from_numpy(X[i:i + bs]).to(device)
            if amp:
                z = torch.from_numpy(Z[i:i + bs]).to(device)
                out.append(model(x, z).float().cpu().numpy())
            else:
                out.append(model(x).float().cpu().numpy())
    return np.concatenate(out)


def _pooled(model, X, device, bs=1024):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model.pooled(torch.from_numpy(X[i:i + bs]).to(device)).cpu())
    return torch.cat(out)


def train_arm(name, model, amp, Xtr, Ztr, ytr, Xva, Zva, yva, fid_va, nfiles, device, out):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    counts = np.bincount(ytr, minlength=4).astype(np.float64)
    weights = ytr.size / (4.0 * counts)                      # = deployed run's class weights
    crit = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    gen = torch.Generator().manual_seed(SEED)                # identical batch order for A and B
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(Ztr),
                                      torch.from_numpy(ytr)),
                        batch_size=BATCH, shuffle=True, generator=gen, pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    best, best_epoch, best_state, stale, history = -1.0, 0, None, 0, []
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tl = tc = ts = 0
        te = time.time()
        for x, z, y in loader:
            x, z, y = x.to(device), z.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x, z) if amp else model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            tl += loss.item() * y.numel()
            tc += (logits.argmax(1) == y).sum().item()
            ts += y.numel()
        lg = _logits(model, Xva, Zva, device, amp)
        vloss = float(crit(torch.from_numpy(lg).to(device),
                           torch.from_numpy(yva).to(device)).item())
        m = metrics_from_cm(per_file_cm(lg.argmax(1), yva, fid_va, nfiles).sum(0))
        row = {"epoch": epoch, "train_loss": tl / ts, "train_accuracy": tc / ts,
               "val_loss": vloss, "seconds": time.time() - te,
               **{f"val_{k}": m[k] for k in ("accuracy", "balanced_accuracy", "macro_f1",
                                            "normal_recall", "false_alarm_rate",
                                            "fault_recall", "recall")}}
        history.append(row)
        print(f"[{name}] ep{epoch} loss={tl / ts:.4f} val_acc={m['accuracy']:.5f} "
              f"val_mF1={m['macro_f1']:.5f} nrec={m['normal_recall']:.4f} "
              f"({row['seconds']:.0f}s)", flush=True)
        if m["macro_f1"] > best + 1e-12:                     # deployed selection rule
            best, best_epoch, stale = m["macro_f1"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale += 1
            if stale >= PATIENCE:
                break
    model.load_state_dict(best_state)
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": best_state, "best_epoch": best_epoch,
                "best_val_macro_f1": best, "model_cfg": MODEL_CFG, "amplitude_input": amp,
                "seed": SEED}, d / "best.pt")
    (d / "history.json").write_text(jdump(history))
    return {"best_epoch": best_epoch, "best_val_macro_f1": best, "epochs_run": len(history),
            "seconds": time.time() - t0,
            "params": int(sum(p.numel() for p in model.parameters() if p.requires_grad))}


def _build_split(df):
    from src.config import LABEL_MAP
    X, S, Y, F, R, paths = [], [], [], [], [], []
    for i, (p, l) in enumerate(zip(df["filepath"], df["label"])):
        o = window_arrays(str(p))
        if o is None:
            continue
        wins, sig, tok = o
        X.append(tok)
        S.append(sig)
        Y.append(np.full(len(tok), LABEL_MAP[l]))
        F.append(np.full(len(tok), len(paths)))
        R.append(wins)
        paths.append(str(p))
    return (np.concatenate(X), np.concatenate(S), np.concatenate(Y).astype(np.int64),
            np.concatenate(F), R, paths)


def cmd_stage2(args):
    import torch
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("stage2 expects a GPU")
    tr, va, te = split_index(args.raw_dir)
    assert not set(te["filepath"]) & (set(tr["filepath"]) | set(va["filepath"]))
    tr, va = _limit(tr, args.max_files), _limit(va, args.max_files)
    global EPOCHS
    EPOCHS = args.epochs
    Xtr, Str, ytr, Ftr, Rtr, ptr = _build_split(tr)
    del Rtr
    Xva, Sva, yva, Fva, Rva, pva = _build_split(va)
    nV = len(pva)
    file_labels = np.array([yva[Fva == i][0] for i in range(nV)])
    t_data = time.time() - t0
    print(f"[stage2] data {t_data:.0f}s train={Xtr.shape} val={Xva.shape}", flush=True)

    ftr = amp_feature(Str, args.amp_feature)
    mu, sd = fit_standardizer(ftr)                            # training windows only
    Ztr = ((ftr - mu) / sd).astype(np.float32)
    Zva = ((amp_feature(Sva, args.amp_feature) - mu) / sd).astype(np.float32)
    (out / "amp_standardizer.json").write_text(jdump({
        "feature": f"{args.amp_feature}(sigma + {AMP_EPS})" if args.amp_feature == "log"
        else "sigma", "mu": mu, "sd": sd, "fitted_on": "all train windows",
        "train_windows": len(Str)}))

    Base, Amp = build_models()
    arms = {}
    _seed_all()
    model_a = Base(**MODEL_CFG).to(device)
    arms["A_control"] = train_arm("A_control", model_a, False, Xtr, Ztr, ytr, Xva, Zva, yva,
                                  Fva, nV, device, out)
    torch.cuda.empty_cache()
    _seed_all()
    model_b = Amp(n_amp=8, **MODEL_CFG).to(device)
    # B == A at initialization (same seed, zero amplitude columns): checked on a batch.
    _seed_all()
    ref = Base(**MODEL_CFG).to(device).eval()
    model_b.eval()
    with torch.no_grad():
        xb = torch.from_numpy(Xva[:256]).to(device)
        zb = torch.from_numpy(Zva[:256]).to(device)
        init_diff = float((ref(xb) - model_b(xb, zb)).abs().max())
    del ref
    arms["B_amplitude"] = train_arm("B_amplitude", model_b, True, Xtr, Ztr, ytr, Xva, Zva, yva,
                                    Fva, nV, device, out)
    arms["B_amplitude"]["init_max_abs_logit_diff_vs_A"] = init_diff
    del Xtr, Ztr

    lg_a = _logits(model_a, Xva, Zva, device, False)
    lg_b = _logits(model_b, Xva, Zva, device, True)
    cm_a = per_file_cm(lg_a.argmax(1), yva, Fva, nV)
    cm_b = per_file_cm(lg_b.argmax(1), yva, Fva, nV)
    idx = boot_indices(file_labels)
    res = {"arms": arms, "amp_feature": args.amp_feature,
           "debug_max_files_per_class": args.max_files, "epochs_budget": EPOCHS,
           "A": {**metrics_from_cm(cm_a.sum(0)), "ci": boot_ci(cm_a, idx)},
           "B": {**metrics_from_cm(cm_b.sum(0)), "ci": boot_ci(cm_b, idx)},
           "paired_B_minus_A": boot_diff(cm_a, cm_b, idx),
           "changed_predictions": int(np.sum(lg_a.argmax(1) != lg_b.argmax(1))),
           "coverage": {"train_files": len(ptr), "val_files": nV, "train_windows": len(ytr),
                        "val_windows": len(yva), "test_files_listed_not_loaded": len(te),
                        "val_files_per_class": np.bincount(file_labels, minlength=4)},
           "ops": {"A": op_counts(0), "B": op_counts(8)},
           "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "torch": torch.__version__, "data_seconds": t_data}
    res["per_file"] = [{"file": pva[i], "label": CLASS_NAMES[file_labels[i]],
                        "windows": int(cm_a[i].sum()),
                        "A_correct": float(np.trace(cm_a[i]) / cm_a[i].sum()),
                        "B_correct": float(np.trace(cm_b[i]) / cm_b[i].sum()),
                        "A_predicted": cm_a[i][file_labels[i]].tolist(),
                        "B_predicted": cm_b[i][file_labels[i]].tolist()} for i in range(nV)]

    # ---- gain study. A sees only z-scored tokens (gain-invariant by construction); B's
    # amplitude input shifts by log(g). Grid: head recomputed on cached pooled features.
    pooled = _pooled(model_b, Xva, device).to(device)
    rng = np.random.default_rng(SEED)

    def b_pred(gains):
        z = ((amp_feature(Sva.astype(np.float64) * gains, args.amp_feature) - mu) / sd)
        with torch.no_grad():
            lg = model_b.head(pooled, torch.from_numpy(z.astype(np.float32)).to(device))
        return lg.argmax(1).cpu().numpy()

    scen = []

    def add(name, kind, gains_per_window):
        p = b_pred(gains_per_window)
        m = metrics_from_cm(per_file_cm(p, yva, Fva, nV).sum(0))
        scen.append({"scenario": name, "kind": kind,
                     **{k: m[k] for k in ("accuracy", "balanced_accuracy", "macro_f1",
                                          "normal_recall", "false_alarm_rate", "fault_recall",
                                          "recall")},
                     "changed_vs_nominal": int(np.sum(p != lg_b.argmax(1)))})

    for g in GLOBAL_GAINS:
        add(f"global x{g}", "global", np.full((1, 8), g))
    for s in SPREADS:
        for k in range(N_DRAWS):     # one fixed gain per channel for the whole validation set
            gch = np.exp(rng.uniform(-np.log1p(s), np.log1p(s), size=(1, 8)))
            add(f"per-channel spread {s} draw {k}", f"spread_{s}", gch)
    for c in range(8):
        for g in (0.5, 2.0):
            gch = np.ones((1, 8))
            gch[0, c] = g
            add(f"channel {c} x{g}", "single_channel", gch)
    # ---- end-to-end check: tokens recomputed from gain-scaled raw windows, both models
    e2e = []
    for name, gch in (("global x0.5", np.full(8, 0.5)), ("global x2.0", np.full(8, 2.0)),
                      ("per-channel spread 0.5 draw 0",
                       np.exp(np.random.default_rng(SEED).uniform(-np.log1p(.5), np.log1p(.5),
                                                                   size=8)))):
        Xg = np.concatenate([tokens_from_raw((w * gch.astype(np.float32)).astype(np.float32))
                             for w in Rva])
        Sg = np.concatenate([(w * gch.astype(np.float32)).astype(np.float32).std(axis=1)
                             for w in Rva])
        Zg = ((amp_feature(Sg, args.amp_feature) - mu) / sd).astype(np.float32)
        pa = _logits(model_a, Xg, Zg, device, False).argmax(1)
        pb = _logits(model_b, Xg, Zg, device, True).argmax(1)
        e2e.append({"scenario": name, "gains": gch,
                    "max_abs_token_change": float(np.max(np.abs(Xg - Xva))),
                    "A_changed_predictions": int(np.sum(pa != lg_a.argmax(1))),
                    "B_changed_predictions": int(np.sum(pb != lg_b.argmax(1))),
                    "A": {k: v for k, v in metrics_from_cm(per_file_cm(
                        pa, yva, Fva, nV).sum(0)).items() if k != "confusion"},
                    "B": {k: v for k, v in metrics_from_cm(per_file_cm(
                        pb, yva, Fva, nV).sum(0)).items() if k != "confusion"}})
        del Xg
    res["gain_study"] = {"B_head_grid": scen, "end_to_end": e2e,
                         "note": "grid: B head recomputed with sigma*g on cached pooled "
                                 "encoder output (tokens are z-scored, hence gain-invariant); "
                                 "end_to_end: tokens and sigma recomputed from scaled raw"}
    res["seconds"] = time.time() - t0
    (out / "stage2_results.json").write_text(jdump(res))
    np.savez_compressed(out / "stage2_val_logits.npz", y=yva, fid=Fva, file_labels=file_labels,
                        logits_A=lg_a, logits_B=lg_b, sigma=Sva, z=Zva)
    (out / "stage2_val_paths.json").write_text(jdump(pva))
    print(jdump({k: res[k] for k in ("arms", "paired_B_minus_A", "changed_predictions")}),
          flush=True)


# --------------------------------------------------------------------------- local
def cmd_verify(args):
    """Light local check: tokens and sigma here equal the training pipeline's arrays."""
    from src.config import DATA_RAW_DIR
    from src.data.make_dataloaders import build_X_y_from_file_index
    tr, va, _ = split_index(DATA_RAW_DIR)
    sub = tr.groupby("label", group_keys=False).head(1).head(args.n_files).reset_index(drop=True)
    X_ref, y_ref, *_ = build_X_y_from_file_index(sub, window_size=WINDOW, stride=WINDOW,
                                                 aggregation_factor=FACTOR)
    X, S, Y, F, R, _ = _build_split(sub)
    ok_tok = bool(np.array_equal(X, X_ref)) and bool(np.array_equal(Y, y_ref))
    from src.data.prepare_dataset import normalize_windows_array
    wins = np.concatenate(R)
    recon = (normalize_windows_array(wins) * S[:, None, :]
             + wins.mean(axis=1, keepdims=True))
    gain_tok = tokens_from_raw((wins * np.float32(2.0)).astype(np.float32))
    print(jdump({"files": len(sub), "windows": len(X), "tokens_identical": ok_tok,
                 "sigma_reconstructs_window_max_err": float(np.max(np.abs(recon - wins))),
                 "gain2_token_max_abs_change": float(np.max(np.abs(gain_tok - X)))}))


# --------------------------------------------------------------------------- report (local)
CLS_COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
ARM_COL = {"A": "#52514e", "B": "#2a78d6"}
CH_SHORT = ["tach", "ax_b1", "rad_b1", "tan_b1", "ax_b2", "rad_b2", "tan_b2", "mic"]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "font.size": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                         "axes.edgecolor": "#8a8984", "legend.frameon": False,
                         "lines.linewidth": 1.4})
    return plt


def _report_checks(R1, R2, L, P1, sp01):
    checks = {}
    nV = len(L["file_labels"])
    for arm in ("A", "B"):
        cm = per_file_cm(L[f"logits_{arm}"].argmax(1), L["y"], L["fid"], nV).sum(0)
        m = metrics_from_cm(cm)
        checks[f"stage2_{arm}_metrics_recomputed_equal"] = all(
            abs(m[k] - R2[arm][k]) < 1e-12 for k in BOOT_KEYS)
    for key, m in R1["models"].items():
        pred = P1[key.replace(":", "__")].astype(np.int64)
        cm = per_file_cm(pred, P1["y"], P1["fid"], len(P1["file_labels"])).sum(0)
        checks[f"stage1_{key}_recomputed_equal"] = abs(
            metrics_from_cm(cm)["balanced_accuracy"] - m["balanced_accuracy"]) < 1e-12
    checks["stage1_files_1365_195"] = (R1["coverage"]["train_files"] == 1365
                                       and R1["coverage"]["val_files"] == 195)
    checks["stage2_files_1365_195"] = (R2["coverage"]["train_files"] == 1365
                                       and R2["coverage"]["val_files"] == 195)
    checks["stage2_windows_333060_47580"] = (R2["coverage"]["train_windows"] == 333060
                                             and R2["coverage"]["val_windows"] == 47580)
    checks["no_debug_limits"] = (not R1.get("debug_max_files_per_class")
                                 and not R2.get("debug_max_files_per_class"))
    checks["B_equals_A_at_init"] = R2["arms"]["B_amplitude"]["init_max_abs_logit_diff_vs_A"] < 1e-5
    checks["params_A_9492_B_9620"] = (R2["arms"]["A_control"]["params"] == 9492
                                      and R2["arms"]["B_amplitude"]["params"] == 9620)
    e2e = R2["gain_study"]["end_to_end"]
    checks["A_end_to_end_gain_changed_predictions_max"] = max(e["A_changed_predictions"]
                                                             for e in e2e)
    grid = {g["scenario"]: g for g in R2["gain_study"]["B_head_grid"]}
    checks["B_head_grid_matches_end_to_end_global"] = all(
        grid[e["scenario"]]["changed_vs_nominal"] == e["B_changed_predictions"]
        for e in e2e if e["scenario"].startswith("global"))
    if sp01 is not None:
        ref = sp01["probe"]["all_channels"]["C"]["balanced_accuracy"]
        got = R1["models"]["logreg:spectral"]["sp01_subset_every_8th_val_window"][
            "balanced_accuracy"]
        checks["stage1_spectral_vs_SP01_C_probe_abs_diff"] = abs(got - ref)
        checks["stage1_spectral_reproduces_SP01_C_probe"] = abs(got - ref) < 0.002
    checks["ALL_BOOLEAN_CHECKS_PASS"] = all(v for v in checks.values() if isinstance(v, bool))
    return checks


def _report_tables(R1, R2, out):
    rows = ["classifier,features,accuracy,balanced_accuracy,bal_ci_lo,bal_ci_hi,macro_f1,"
            "normal_recall,nrec_ci_lo,nrec_ci_hi,false_alarm_rate,fault_recall,"
            "precision_N,precision_I,precision_M,precision_B,recall_N,recall_I,recall_M,recall_B"]
    for key, m in R1["models"].items():
        c, f = key.split(":")
        rows.append(",".join([c, f] + [f"{m[k]:.5f}" for k in ("accuracy", "balanced_accuracy")]
                             + [f"{x:.5f}" for x in m["ci"]["balanced_accuracy"]]
                             + [f"{m['macro_f1']:.5f}", f"{m['normal_recall']:.5f}"]
                             + [f"{x:.5f}" for x in m["ci"]["normal_recall"]]
                             + [f"{m['false_alarm_rate']:.5f}", f"{m['fault_recall']:.5f}"]
                             + [f"{x:.5f}" for x in m["precision"] + m["recall"]]))
    (out / "stage1_probe_metrics.csv").write_text("\n".join(rows) + "\n")
    rows = ["model,accuracy,balanced_accuracy,macro_f1,normal_recall,false_alarm_rate,"
            "fault_recall,precision_N,precision_I,precision_M,precision_B,recall_N,recall_I,"
            "recall_M,recall_B,best_epoch,epochs_run,params,mac_per_window"]
    for arm, key in (("A", "A_control"), ("B", "B_amplitude")):
        m, a = R2[arm], R2["arms"][key]
        rows.append(",".join([key] + [f"{m[k]:.5f}" for k in BOOT_KEYS]
                             + [f"{x:.5f}" for x in m["precision"] + m["recall"]]
                             + [str(a["best_epoch"]), str(a["epochs_run"]), str(a["params"]),
                                str(R2["ops"][arm]["mac_total"])]))
    (out / "stage2_metrics.csv").write_text("\n".join(rows) + "\n")
    rows = ["file,label,windows,A_correct,B_correct,A_pred_N,A_pred_I,A_pred_M,A_pred_B,"
            "B_pred_N,B_pred_I,B_pred_M,B_pred_B"]
    for r in R2["per_file"]:
        rows.append(",".join([r["file"].replace(",", ";"), r["label"], str(r["windows"]),
                              f"{r['A_correct']:.5f}", f"{r['B_correct']:.5f}"]
                             + [str(x) for x in r["A_predicted"] + r["B_predicted"]]))
    (out / "stage2_per_file.csv").write_text("\n".join(rows) + "\n")
    rows = ["scenario,kind,accuracy,balanced_accuracy,macro_f1,normal_recall,false_alarm_rate,"
            "fault_recall,changed_vs_nominal"]
    for g in R2["gain_study"]["B_head_grid"]:
        rows.append(",".join([g["scenario"], g["kind"]] + [f"{g[k]:.5f}" for k in BOOT_KEYS]
                             + [str(g["changed_vs_nominal"])]))
    (out / "stage2_gain_study_B.csv").write_text("\n".join(rows) + "\n")


def _fig_stage1(plt, R1, S, fig):
    feats = ["amp_sigma", "amp_logsigma", "spectral", "spectral+amp_logsigma",
             "spectral+amp_sigma"]
    flab = ["σ only", "log σ only", "spectral", "spectral + log σ", "spectral + σ"]
    f, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for a, (met, title) in zip(axs, (("balanced_accuracy", "balanced accuracy"),
                                     ("normal_recall", "Normal recall"),
                                     ("fault_recall", "fault-detection recall"))):
        for j, clf in enumerate(("logreg", "hgb")):
            y = np.arange(len(feats))[::-1] + (0.18 if j == 0 else -0.18)
            v = [R1["models"][f"{clf}:{x}"][met] * 100 for x in feats]
            lo = [R1["models"][f"{clf}:{x}"]["ci"][met][0] * 100 for x in feats]
            hi = [R1["models"][f"{clf}:{x}"]["ci"][met][1] * 100 for x in feats]
            a.hlines(y, lo, hi, color="#b4b2a9", lw=2)
            a.plot(v, y, "o" if j == 0 else "s", color=["#2a78d6", "#eb6834"][j], ms=6,
                   label={"logreg": "logistic regression", "hgb": "gradient-boosted trees"}[clf])
        a.set_title(title + " (%)", loc="left")
        a.set_yticks(np.arange(len(feats))[::-1], flab)
    axs[0].legend(fontsize=7, loc="lower left")
    f.suptitle("Stage 1 — lightweight probes, train → validation (all 47,580 windows; 95% "
               "file-bootstrap CI)", x=0.01, ha="left", fontsize=9.5)
    f.tight_layout()
    f.savefig(fig / "fig01_stage1_probes.png")
    plt.close(f)

    f, axs = plt.subplots(2, 4, figsize=(12, 5), sharex=True)
    fid, yy = S["train_fid"], S["train_y"]
    nf = int(fid.max()) + 1
    lab = np.array([yy[fid == i][0] for i in range(nf)])
    for c in range(8):
        a = axs.flat[c]
        ls = np.log10(S["train_sigma"][:, c].astype(np.float64) + AMP_EPS)
        med = np.array([np.median(ls[fid == i]) for i in range(nf)])
        data = [med[lab == k] for k in range(4)]
        bp = a.boxplot(data, widths=0.55, patch_artist=True, showfliers=False)
        for patch, col in zip(bp["boxes"], CLS_COL):
            patch.set_facecolor(col)
            patch.set_alpha(0.5)
        for k in range(4):
            jit = np.random.default_rng(k).uniform(-0.18, 0.18, len(data[k]))
            a.plot(np.full(len(data[k]), k + 1) + jit, data[k], ".", ms=2, color=CLS_COL[k])
        a.set_title(CH_SHORT[c], loc="left")
        a.set_xticks([1, 2, 3, 4], ["N", "I", "M", "B"])
    for a in axs[:, 0]:
        a.set_ylabel("log10 σ (file median)")
    f.suptitle("Window amplitude per class — train files (N normal, I imbalance, "
               "M misalignment, B bearing fault)", x=0.01, ha="left", fontsize=9.5)
    f.tight_layout()
    f.savefig(fig / "fig02_log_sigma_by_class.png")
    plt.close(f)


def _fig_stage2(plt, R2, H, fig):
    f, axs = plt.subplots(1, 4, figsize=(13, 3.2))
    for arm, lab in (("A", "A control"), ("B", "B amplitude-aware")):
        ep = [r["epoch"] for r in H[arm]]
        for a, key, tt in zip(axs, ("train_loss", "val_macro_f1", "val_normal_recall",
                                    "val_false_alarm_rate"),
                              ("train loss", "val macro-F1", "val Normal recall",
                               "val false-alarm rate")):
            a.plot(ep, [r[key] for r in H[arm]], color=ARM_COL[arm], label=lab,
                   ls="-" if arm == "A" else "--", marker="o", ms=3)
            a.set_title(tt, loc="left")
            a.set_xlabel("epoch")
        be = R2["arms"]["A_control" if arm == "A" else "B_amplitude"]["best_epoch"]
        for a in axs[1:]:
            a.axvline(be, color=ARM_COL[arm], lw=0.8, ls=":")
    axs[0].legend(fontsize=7)
    f.suptitle("Training curves (dotted vertical: selected epoch = best validation macro-F1)",
               x=0.01, ha="left", fontsize=9.5)
    f.tight_layout()
    f.savefig(fig / "fig03_training_curves.png")
    plt.close(f)

    f, axs = plt.subplots(1, 2, figsize=(9, 3.8))
    for a, arm, tt in zip(axs, ("A", "B"), ("A  control", "B  amplitude-aware")):
        cm = np.array(R2[arm]["confusion"])
        pct = cm / cm.sum(1, keepdims=True) * 100
        a.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                a.text(j, i, f"{pct[i, j]:.1f}%\n({cm[i, j]})", ha="center", va="center",
                       fontsize=7, color="white" if pct[i, j] > 60 else "#0b0b0b")
        a.set_xticks(range(4), ["N", "I", "M", "B"])
        a.set_yticks(range(4), ["N", "I", "M", "B"])
        a.set_xlabel("predicted")
        a.set_ylabel("true")
        a.grid(False)
        a.set_title(tt, loc="left")
    f.suptitle("Validation confusion matrices (row %, window counts)", x=0.01, ha="left",
               fontsize=9.5)
    f.tight_layout()
    f.savefig(fig / "fig04_confusion_matrices.png")
    plt.close(f)

    D = R2["paired_B_minus_A"]
    lab = {"accuracy": "accuracy", "balanced_accuracy": "balanced accuracy",
           "macro_f1": "macro-F1", "normal_recall": "Normal recall",
           "false_alarm_rate": "false-alarm rate (lower is better)",
           "fault_recall": "fault-detection recall"}
    f, a = plt.subplots(figsize=(7, 3.2))
    yy = np.arange(len(BOOT_KEYS))[::-1]
    for y_, k in zip(yy, BOOT_KEYS):
        a.hlines(y_, D[k]["ci"][0] * 100, D[k]["ci"][1] * 100, color="#b4b2a9", lw=2.5)
        a.plot(D[k]["point"] * 100, y_, "o", color="#2a78d6", ms=7)
        a.text(D[k]["point"] * 100, y_ + 0.28, f"{D[k]['point'] * 100:+.2f}", ha="center",
               fontsize=7.5)
    a.axvline(0, color="#52514e", lw=0.8)
    a.set_yticks(yy, [lab[k] for k in BOOT_KEYS])
    a.set_xlabel("B − A (percentage points), paired 95% file-bootstrap CI")
    a.set_title("Amplitude-aware minus control, validation", loc="left")
    f.tight_layout()
    f.savefig(fig / "fig05_paired_differences.png")
    plt.close(f)

    pf = R2["per_file"]
    f, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    nf = [r for r in pf if r["label"] == "normal"]
    x = np.arange(len(nf))
    axs[0].bar(x - 0.18, [r["A_correct"] * 100 for r in nf], 0.34, color=ARM_COL["A"],
               label="A control")
    axs[0].bar(x + 0.18, [r["B_correct"] * 100 for r in nf], 0.34, color=ARM_COL["B"],
               label="B amplitude-aware")
    axs[0].set_xticks(x, [Path(r["file"]).name.replace(".csv", "") for r in nf], rotation=25,
                      ha="right")
    axs[0].set_ylabel("windows classified Normal (%)")
    axs[0].set_ylim(0, 105)
    axs[0].legend(fontsize=7, loc="lower left")
    axs[0].set_title("The 5 Normal validation recordings", loc="left")
    for k in range(4):
        rr = [r for r in pf if r["label"] == CLASS_NAMES[k]]
        axs[1].plot([r["A_correct"] * 100 for r in rr], [r["B_correct"] * 100 for r in rr], "o",
                    ms=4, color=CLS_COL[k], alpha=0.8, label=CLASS_NAMES[k])
    axs[1].plot([0, 100], [0, 100], color="#8a8984", lw=0.8)
    axs[1].set_xlabel("A: % windows correct (per file)")
    axs[1].set_ylabel("B: % windows correct")
    axs[1].legend(fontsize=7)
    axs[1].set_title("All 195 validation files", loc="left")
    f.tight_layout()
    f.savefig(fig / "fig06_per_file.png")
    plt.close(f)

    G = R2["gain_study"]["B_head_grid"]
    glob_ = [g for g in G if g["kind"] == "global"]
    gains = [float(g["scenario"].split("x")[1]) for g in glob_]
    f, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for met, col, ls in (("balanced_accuracy", "#2a78d6", "-"),
                         ("normal_recall", "#eb6834", "--"), ("fault_recall", "#1baf7a", "-.")):
        axs[0].plot(gains, [g[met] * 100 for g in glob_], color=col, ls=ls, marker="o", ms=4,
                    label="B " + met.replace("_", " "))
        axs[0].axhline(R2["A"][met] * 100, color=col, lw=0.8, ls=":")
    axs[0].set_xscale("log")
    axs[0].set_xticks(gains, [f"{g:g}" for g in gains])
    axs[0].minorticks_off()
    axs[0].set_xlabel("common gain applied to all 8 channels")
    axs[0].set_ylabel("%")
    axs[0].legend(fontsize=6.5, loc="lower center")
    axs[0].set_title("a  Global gain (dotted: A, gain-invariant)", loc="left")
    for i, s in enumerate(SPREADS):
        v = [g["balanced_accuracy"] * 100 for g in G if g["kind"] == f"spread_{s}"]
        nr = [g["normal_recall"] * 100 for g in G if g["kind"] == f"spread_{s}"]
        axs[1].plot(np.full(len(v), i) - 0.1, v, "o", color="#2a78d6", ms=5,
                    label="balanced acc." if i == 0 else None)
        axs[1].plot(np.full(len(nr), i) + 0.1, nr, "s", color="#eb6834", ms=5,
                    label="Normal recall" if i == 0 else None)
    axs[1].axhline(R2["A"]["balanced_accuracy"] * 100, color="#2a78d6", lw=0.8, ls=":")
    axs[1].axhline(R2["A"]["normal_recall"] * 100, color="#eb6834", lw=0.8, ls=":")
    axs[1].set_xticks(range(len(SPREADS)), [f"±{int(s * 100)}%" for s in SPREADS])
    axs[1].set_xlabel("independent per-channel gain error (5 draws each)")
    axs[1].legend(fontsize=6.5)
    axs[1].set_title("b  Per-channel gain mismatch, model B", loc="left")
    sc = np.zeros((2, 8))
    for g in G:
        if g["kind"] == "single_channel":
            c = int(g["scenario"].split()[1])
            j = 0 if g["scenario"].endswith("x0.5") else 1
            sc[j, c] = (g["balanced_accuracy"] - R2["B"]["balanced_accuracy"]) * 100
    lim = max(1.0, float(np.abs(sc).max()))
    im = axs[2].imshow(sc, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
    for j in range(2):
        for c in range(8):
            axs[2].text(c, j, f"{sc[j, c]:+.1f}", ha="center", va="center", fontsize=7)
    axs[2].set_xticks(range(8), CH_SHORT, rotation=30)
    axs[2].set_yticks([0, 1], ["×0.5", "×2"])
    axs[2].grid(False)
    axs[2].set_title("c  One channel's gain changed: Δ balanced acc. (pp)", loc="left")
    f.colorbar(im, ax=axs[2], shrink=0.8)
    f.tight_layout()
    f.savefig(fig / "fig07_gain_robustness.png")
    plt.close(f)


def cmd_report(args):
    """Figures, CSV tables and an independent re-computation from the Kaggle outputs."""
    s1, s2, out = Path(args.stage1), Path(args.stage2), Path(args.out)
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    R1 = json.loads((s1 / "stage1_results.json").read_text())
    R2 = json.loads((s2 / "stage2_results.json").read_text())
    L = np.load(s2 / "stage2_val_logits.npz")
    P1 = np.load(s1 / "stage1_val_predictions.npz")
    sp01 = Path(args.sp01_results)
    checks = _report_checks(R1, R2, L, P1,
                            json.loads(sp01.read_text()) if sp01.exists() else None)
    (out / "sanity_checks.json").write_text(jdump(checks))
    _report_tables(R1, R2, out)
    plt = _plt()
    _fig_stage1(plt, R1, np.load(s1 / "stage1_sigma.npz"), fig)
    H = {arm: json.loads((s2 / key / "history.json").read_text())
         for arm, key in (("A", "A_control"), ("B", "B_amplitude"))}
    _fig_stage2(plt, R2, H, fig)
    print(jdump(checks))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stage1")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    p.add_argument("--max-files", type=int, default=0, help="debug: files per class")
    p = sub.add_parser("stage2")
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--amp-feature", choices=["log", "linear"], default="log")
    p.add_argument("--allow-cpu", action="store_true")
    p.add_argument("--max-files", type=int, default=0, help="debug: files per class")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p = sub.add_parser("verify")
    p.add_argument("--n-files", type=int, default=4)
    p = sub.add_parser("report")
    p.add_argument("--stage1", required=True)
    p.add_argument("--stage2", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sp01-results", default="artifacts/research/SP01_20261218/results.json")
    args = ap.parse_args()
    {"stage1": cmd_stage1, "stage2": cmd_stage2, "verify": cmd_verify,
     "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
