"""SP03 follow-up, Phase A: independent audit of the SP03 benchmark (local, no training).

Everything here reads existing artifacts or lists raw files. It never trains a model and never
reads the content of a test-split file, except for the byte-level SHA-256 in `hashes`, which
looks for duplicate recordings across splits and does not parse the signal.

  split    re-derive the file-level split from the raw-file listing with the project's own
           split_file_index; check it against every SP03 cache_meta.json; report recording
           overlap, condition (fault setup) overlap and speed proximity between train and
           validation
  metrics  recompute every SP03 metric from the saved predictions (window level, recording
           level and per-recording majority vote) and compare them with result.json
  curves   learning-curve diagnostics from history.json: train accuracy, best vs last epoch,
           stop reason, and the optimism of selecting the checkpoint on the reported set
  hashes   SHA-256 of every raw CSV, to find byte-identical recordings across splits
  all      split + metrics + curves

Usage:  python -m tools.research.sp03f_audit all
        python -m tools.research.sp03f_audit hashes --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SP03 = ROOT / "artifacts" / "research" / "SP03_20261218"
OUT = ROOT / "artifacts" / "research" / "SP03_FOLLOWUP" / "audit"
CLASSES = ["normal", "imbalance", "misalignment", "bearing_fault"]
FOLDER_CLASS = {"normal": 0, "imbalance": 1, "horizontal-misalignment": 2,
                "vertical-misalignment": 2, "overhang": 3, "underhang": 3}


def jdump(obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        raise TypeError(type(o).__name__)
    return json.dumps(obj, default=conv, indent=1)


def rel(p):
    return str(p).replace("\\", "/").split("/mafaulda/", 1)[-1]


def cond_of(r):
    return "/".join(r.split("/")[:-1])


# =========================================================================== split
def cmd_split(_args):
    from src.config import DATA_RAW_DIR, LABEL_MAP
    from tools.research.sp02_amplitude import split_index
    tr, va, te = split_index(DATA_RAW_DIR)
    S = {"train": [rel(p) for p in tr["filepath"]], "val": [rel(p) for p in va["filepath"]],
         "test": [rel(p) for p in te["filepath"]]}
    lab = {rel(p): LABEL_MAP[l] for df in (tr, va, te) for p, l in zip(df["filepath"], df["label"])}
    checks = {}
    sets = {k: set(v) for k, v in S.items()}
    checks["recording_disjoint"] = all(not (sets[a] & sets[b]) for a, b in
                                       (("train", "val"), ("train", "test"), ("val", "test")))
    checks["no_duplicate_paths"] = all(len(v) == len(set(v)) for v in S.values())
    # label from the project's index vs. independent folder -> class rule
    checks["label_matches_folder"] = all(FOLDER_CLASS[r.split("/")[0]] == lab[r] for r in lab)
    # every SP03 run used exactly this train/val partition and these labels
    metas = sorted(SP03.glob("runs/*/cache_meta.json"))
    per_meta = {}
    for m in metas:
        F = json.loads(m.read_text())["files"]
        ok_split = ({f["path"] for f in F if f["split"] == "train"} == sets["train"]
                    and {f["path"] for f in F if f["split"] == "val"} == sets["val"])
        ok_label = all(lab[f["path"]] == f["label"] for f in F)
        ok_test_absent = not ({f["path"] for f in F} & sets["test"])
        ok_rows = all(f["windows"] == 244 for f in F)
        per_meta[m.parent.name] = dict(split_matches=ok_split, labels_match=ok_label,
                                       test_files_absent=ok_test_absent, all_244_windows=ok_rows)
    checks["cache_meta"] = per_meta
    checks["cache_meta_all_ok"] = all(all(v.values()) for v in per_meta.values())
    # class / condition composition
    comp = {s: Counter(CLASSES[lab[r]] for r in v) for s, v in S.items()}
    cond = {s: Counter(cond_of(r) for r in v) for s, v in S.items()}
    # condition overlap: a val recording whose exact fault setup (class/sub-type/severity) also
    # has training recordings; and the nearest training speed of the same setup
    speed = {r: float(Path(r).stem) for r in lab}
    by_cond_train = defaultdict(list)
    for r in S["train"]:
        by_cond_train[cond_of(r)].append(speed[r])
    rows = []
    for r in S["val"]:
        sp = np.asarray(by_cond_train.get(cond_of(r), []))
        rows.append({"path": r, "label": CLASSES[lab[r]], "cond": cond_of(r),
                     "train_recordings_same_setup": int(len(sp)),
                     "nearest_train_speed_gap_hz": float(np.min(np.abs(sp - speed[r]))) if len(sp)
                     else None})
    gaps = np.array([x["nearest_train_speed_gap_hz"] for x in rows
                     if x["nearest_train_speed_gap_hz"] is not None])
    overlap = {"val_recordings": len(rows),
               "val_with_same_setup_in_train": int(sum(x["train_recordings_same_setup"] > 0
                                                       for x in rows)),
               "setups_total": len(set(cond_of(r) for r in lab)),
               "nearest_speed_gap_hz": {"median": float(np.median(gaps)),
                                        "p90": float(np.percentile(gaps, 90)),
                                        "max": float(gaps.max())}}
    res = {"checks": checks, "composition": comp, "setups_per_split": {s: len(c) for s, c in
                                                                       cond.items()},
           "condition_overlap": overlap,
           "notes": ["The split is stratified by the 4-class label only (sklearn "
                     "train_test_split, seed 42), not by fault setup or speed.",
                     "A 'setup' is the folder path without the file name, e.g. "
                     "imbalance/20g or underhang/outer_race/35g; recordings of one setup "
                     "differ only in rotation speed."]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "split_audit.json").write_text(jdump(res))
    man = OUT.parent / "manifests"
    man.mkdir(parents=True, exist_ok=True)
    for s, v in S.items():
        (man / f"split_{s}.csv").write_text("path,label,setup,speed_hz\n" + "".join(
            f"{r},{lab[r]},{cond_of(r)},{speed[r]}\n" for r in sorted(v)))
    (man / "val_setup_overlap.json").write_text(jdump(rows))
    print(jdump({"checks": {k: v for k, v in checks.items() if k != "cache_meta"},
                 "composition": comp, "condition_overlap": overlap}))
    return res


# =========================================================================== metrics
def cm_of(pred, y):
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (np.asarray(y, int), np.asarray(pred, int)), 1)
    return cm


def metrics(cm):
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm).astype(float)
    rec = tp / np.maximum(cm.sum(1), 1)
    prec = tp / np.maximum(cm.sum(0), 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return {"accuracy": tp.sum() / max(cm.sum(), 1), "balanced_accuracy": rec.mean(),
            "macro_f1": f1.mean(), "precision": prec, "recall": rec,
            "false_alarm_rate": cm[0, 1:].sum() / max(cm[0].sum(), 1),
            "fault_recall": cm[1:, 1:].sum() / max(cm[1:].sum(), 1), "n": int(cm.sum())}


def recording_view(pred, y, fid):
    """Per-recording window accuracy and the per-recording majority vote."""
    out = []
    for f in np.unique(fid):
        m = fid == f
        yy = int(y[m][0])
        assert (y[m] == yy).all(), "label not constant within a recording"
        votes = np.bincount(pred[m], minlength=4)
        out.append({"fid": int(f), "y": yy, "windows": int(m.sum()),
                    "window_acc": float((pred[m] == yy).mean()), "vote": int(votes.argmax())})
    return out


def _pred_of(P, prefix):
    if f"{prefix}_logits" in P.files:
        return P[f"{prefix}_logits"].argmax(1)
    return P[f"{prefix}_pred"].astype(int)


def cmd_metrics(_args):
    meta = json.loads((SP03 / "runs" / "r1" / "cache_meta.json").read_text())["files"]
    paths = [f["path"] for f in meta]
    rows, worst, mism = [], {}, []
    for rj in sorted(SP03.glob("runs/*/*/result.json")):
        job = rj.parent
        if not (job / "preds.npz").exists():
            continue
        R = json.loads(rj.read_text())
        P = np.load(job / "preds.npz")
        for part in ("sel", "report"):
            if f"{part}_y" not in P.files:
                continue
            y, fid = P[f"{part}_y"].astype(int), P[f"{part}_fid"].astype(int)
            pred = _pred_of(P, part)
            # labels in the predictions file vs. the recording's label in the cache meta
            lab_ok = bool(all(meta[f]["label"] == yy for f, yy in
                              zip(*np.unique(np.stack([fid, y]), axis=1))))
            m = metrics(cm_of(pred, y))
            stored = R["selection" if part == "sel" else "report"]
            d = max(abs(m[k] - stored[k]) for k in ("accuracy", "balanced_accuracy", "macro_f1"))
            if d > 1e-9:
                mism.append({"job": f"{job.parent.name}/{job.name}", "part": part, "max_abs_diff": d})
            rv = recording_view(pred, y, fid)
            vote = metrics(cm_of([r["vote"] for r in rv], [r["y"] for r in rv]))
            per_cls_files = Counter(r["y"] for r in rv)
            rows.append({
                "kernel": job.parent.name, "job": job.name, "part": part,
                "family": R["job"].get("family", R["job"].get("clf", "") + "-" + R["job"].get("feat", "")),
                "split": R["job"].get("split"), "seed": R["job"].get("seed"),
                "frac": R["job"].get("frac", 1.0), "noise_aug": int(bool(R["job"].get("noise_aug"))),
                "windows": m["n"], "recordings": len(rv),
                "normal_recordings": per_cls_files.get(0, 0),
                "accuracy": m["accuracy"], "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"], "normal_recall": m["recall"][0],
                "false_alarm_rate": m["false_alarm_rate"], "fault_recall": m["fault_recall"],
                **{f"recall_{c}": m["recall"][i] for i, c in enumerate(CLASSES)},
                **{f"precision_{c}": m["precision"][i] for i, c in enumerate(CLASSES)},
                "min_recording_acc": min(r["window_acc"] for r in rv),
                "recordings_below_90pct": sum(r["window_acc"] < 0.9 for r in rv),
                "vote_accuracy": vote["accuracy"], "vote_balanced_accuracy": vote["balanced_accuracy"],
                "vote_errors": int(sum(r["vote"] != r["y"] for r in rv)),
                "labels_consistent_with_meta": lab_ok, "stored_metric_max_abs_diff": d})
            worst[f"{job.parent.name}/{job.name}/{part}"] = [
                {"path": paths[r["fid"]], "class": CLASSES[r["y"]], "window_acc": r["window_acc"],
                 "vote": CLASSES[r["vote"]]}
                for r in sorted(rv, key=lambda r: r["window_acc"])[:5]]
    OUT.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    (OUT / "recomputed_metrics.csv").write_text(",".join(keys) + "\n" + "".join(
        ",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n"
        for r in rows))
    (OUT / "worst_recordings.json").write_text(jdump(worst))
    summary = {"jobs_parts": len(rows), "stored_metric_mismatches": mism,
               "all_labels_consistent": all(r["labels_consistent_with_meta"] for r in rows)}
    (OUT / "metrics_audit.json").write_text(jdump(summary))
    print(jdump(summary))
    return rows


# =========================================================================== curves
def cmd_curves(_args):
    rows = []
    for hj in sorted(SP03.glob("runs/*/*/history.json")):
        H = json.loads(hj.read_text())
        R = json.loads((hj.parent / "result.json").read_text())
        if not H:
            continue
        job = R["job"]
        f1 = np.array([h["sel_macro_f1"] for h in H])
        b = int(f1.argmax())
        tail = f1[max(0, len(f1) - 5):]
        budget, pat = job.get("epochs", 60), job.get("patience", 12)
        rows.append({
            "kernel": hj.parent.parent.name, "job": hj.parent.name, "family": job["family"],
            "split": job["split"], "seed": job["seed"], "frac": job.get("frac", 1.0),
            "noise_aug": int(bool(job.get("noise_aug"))), "epochs_run": len(H),
            "best_epoch": b + 1,
            "stop": "budget" if len(H) >= budget else ("patience" if len(H) - (b + 1) >= pat
                                                       else "other"),
            "train_acc_at_best": H[b]["train_acc"], "train_acc_last": H[-1]["train_acc"],
            "train_loss_last": H[-1]["train_loss"], "sel_macro_f1_best": float(f1[b]),
            "sel_macro_f1_last5_mean": float(tail.mean()),
            # optimism of choosing the epoch on the very set that is reported
            "selection_optimism_f1": float(f1[b] - tail.mean()),
            "sel_macro_f1_epoch_sd_last10": float(f1[-10:].std())})
    keys = list(rows[0])
    (OUT / "learning_curves.csv").write_text(",".join(keys) + "\n" + "".join(
        ",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + "\n"
        for r in rows))
    agg = defaultdict(list)
    for r in rows:
        if r["split"] == "random" and r["frac"] == 1.0:
            agg[(r["family"], r["noise_aug"])].append(r)
    summ = {f"{k[0]}{'+noise' if k[1] else ''}": {
        "n": len(v), "train_acc_last_mean": float(np.mean([r["train_acc_last"] for r in v])),
        "best_epoch": [r["best_epoch"] for r in v], "stop": [r["stop"] for r in v],
        "selection_optimism_f1_mean": float(np.mean([r["selection_optimism_f1"] for r in v]))}
        for k, v in sorted(agg.items())}
    (OUT / "learning_curves_summary.json").write_text(jdump(summ))
    print(jdump(summ))
    return rows


# =========================================================================== hashes
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def cmd_hashes(args):
    from src.config import DATA_RAW_DIR
    split = {}
    for s in ("train", "val", "test"):
        p = OUT.parent / "manifests" / f"split_{s}.csv"
        for line in p.read_text().splitlines()[1:]:
            split[line.split(",")[0]] = s
    files = sorted(split)
    with Pool(args.workers) as pool:
        digests = pool.map(_sha, [str(Path(DATA_RAW_DIR) / f) for f in files], chunksize=8)
    groups = defaultdict(list)
    for f, d in zip(files, digests):
        groups[d].append(f)
    dup = [{"sha256": d, "files": [{"path": f, "split": split[f]} for f in v]}
           for d, v in groups.items() if len(v) > 1]
    res = {"files": len(files), "unique_digests": len(groups), "duplicate_groups": dup,
           "cross_split_duplicates": [g for g in dup if len({x["split"] for x in g["files"]}) > 1]}
    (OUT.parent / "manifests" / "raw_sha256.csv").write_text("path,split,sha256\n" + "".join(
        f"{f},{split[f]},{d}\n" for f, d in zip(files, digests)))
    (OUT / "raw_hash_audit.json").write_text(jdump(res))
    print(jdump({k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["split", "metrics", "curves", "hashes", "all"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "all":
        for f in (cmd_split, cmd_metrics, cmd_curves):
            f(a)
    else:
        {"split": cmd_split, "metrics": cmd_metrics, "curves": cmd_curves,
         "hashes": cmd_hashes}[a.cmd](a)


if __name__ == "__main__":
    main()
