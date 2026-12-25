"""SP03 follow-up analysis (local): tables, pre-registered selections, paired bootstrap CIs.

  summarize  --runs DIR [DIR ...]   one row per finished job -> runs_table.csv / .json
  select     --stage s2|s3|s3long   apply the pre-registered selection rule (selection-set
                                    metrics only) and update selections.json
  compare    --a PREFIX --b PREFIX  paired, class-stratified recording bootstrap of the
                                    report-set balanced accuracy, seed-mean (e.g. S7_Cbest_speed_mid
                                    vs S7_Tbest_speed_mid; seeds _s0/_s1/_s2 are paired by suffix)

Selections never read report-set numbers (asserted by reading only the 'sel' block and
history.json).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FOLLOW = ROOT / "artifacts" / "research" / "SP03_FOLLOWUP"
SEL = FOLLOW / "selections.json"
N_BOOT = 2000


def jdump(o):
    def conv(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x).__name__)
    return json.dumps(o, default=conv, indent=1)


def find_jobs(roots):
    out = {}
    for r in roots:
        for p in Path(r).glob("**/result.json"):
            if p.parent.name.startswith(("S", "D")):
                out[p.parent.name] = p.parent
    return out


def row_of(d):
    R = json.loads((d / "result.json").read_text())
    if R.get("job", {}).get("kind") == "dupcheck":
        return None
    H = [h for h in json.loads((d / "history.json").read_text()) if "epoch" in h]
    j = R["job"]
    rec = R["recipe"]
    row = {"id": d.name, "stage": d.name.split("_")[0], "model": j["model"], "protocol": j["protocol"],
           "seed": j["seed"], "window": j.get("window", 1024), "factor": j.get("factor", 4),
           "agg": j.get("agg", "mean"), "amp": j.get("amp", 0), "noise_aug": j.get("noise_aug", 0),
           "frac": j.get("frac", 1.0), "label_shuffle": j.get("label_shuffle", ""),
           "lr": rec["lr"], "wd": rec["wd"], "epochs": rec["epochs"], "opt": rec["opt"],
           "family_tag": j.get("family_tag", ""), "params": R["params"], "L": R["L"],
           "best_epoch": R["best_epoch"], "epochs_run": R["epochs_run"],
           "train_probe_acc_best": H[R["best_epoch"] - 1]["train_probe_acc"] if H else None,
           "train_probe_acc_last": H[-1]["train_probe_acc"] if H else None,
           "train_seconds": R["train_seconds"], "total_seconds": R["total_seconds"]}
    for part in ("sel", "report"):
        m = R[part]
        for k in ("balanced_accuracy", "macro_f1", "accuracy", "normal_recall", "false_alarm_rate",
                  "fault_recall", "missed_fault_rate", "vote_balanced_accuracy", "worst_recording_acc",
                  "recordings_below_90pct", "vote_errors"):
            row[f"{part}_{k}"] = m.get(k)
        for i, c in enumerate(("normal", "imbalance", "misalignment", "bearing")):
            row[f"{part}_recall_{c}"] = m["recall"][i] if m["classes_present"][i] else None
    return row


def cmd_summarize(a):
    rows = [r for r in (row_of(d) for d in sorted(find_jobs(a.runs).values())) if r]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with open(out / "runs_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    (out / "runs_table.json").write_text(jdump(rows))
    print(f"{len(rows)} jobs -> {out}")
    return rows


def load_rows():
    return json.loads((FOLLOW / "analysis" / "runs_table.json").read_text())


def cmd_select(a):
    from tools.research.sp03f_jobs import FAMILY, MODELS, SCREEN
    from tools.research.sp03f_models import cost
    rows = load_rows()
    sel = json.loads(SEL.read_text()) if SEL.exists() else {"log": []}
    if a.stage == "s2":
        score = defaultdict(list)
        for r in rows:
            if r["stage"] == "S2" and r["protocol"] in SCREEN:
                m = r["id"].split("_")[1]
                score[m].append(r["sel_macro_f1"])
        table = {m: {"mean_sel_macro_f1": float(np.mean(v)), "n": len(v),
                     "mac": cost(MODELS[m])["total_mac"]} for m, v in score.items()}
        assert all(t["n"] == len(SCREEN) for t in table.values()), table
        best = {}
        for fam in ("transformer", "cnn", "hybrid"):
            cand = [m for m in table if FAMILY[m] == fam]
            top = max(table[m]["mean_sel_macro_f1"] for m in cand)
            tied = [m for m in cand if table[m]["mean_sel_macro_f1"] >= top - 0.002]
            best[fam] = min(tied, key=lambda m: table[m]["mac"])
        sel.update(best=best, s2_table=table)
        sel["log"].append({"stage": "s2", "rule": "max mean selection macro-F1 over 4 protocols; "
                                                  "ties within 0.2 pp -> fewer MACs", "best": best})
    elif a.stage in ("s3", "s3long"):
        score = defaultdict(list)
        for r in rows:
            if r["stage"] == "S3" and r["family_tag"]:
                score[(r["family_tag"], r["id"].split("_")[1].split("-", 1)[1], r["lr"], r["wd"],
                       r["epochs"])].append(r["sel_macro_f1"])
        table = {f"{k[0]}|{k[1]}|lr{k[2]}|wd{k[3]}|e{k[4]}": {"mean_sel_macro_f1": float(np.mean(v)),
                                                           "n": len(v)} for k, v in score.items()}
        grid_best, final = {}, {}
        for tag in sorted({k[0] for k in score}):
            grid = {k: v for k, v in score.items() if k[0] == tag and k[4] == 40 and len(v) == 2}
            assert len(grid) == 6, (tag, len(grid))
            g = max(grid, key=lambda k: np.mean(grid[k]))
            grid_best[tag] = {"model": g[1], "lr": g[2], "wd": g[3], "epochs": 40}
            allc = {k: v for k, v in score.items() if k[0] == tag and len(v) == 2}
            f = max(allc, key=lambda k: np.mean(allc[k]))
            final[tag] = {"model": f[1], "lr": f[2], "wd": f[3], "epochs": f[4],
                          "configs_compared": len(allc)}
        sel["grid_best"] = grid_best
        sel["s3_table"] = table
        if a.stage == "s3long":
            assert all(v["configs_compared"] == 8 for v in final.values()), final  # 6 grid + e120 + R0
            sel["final_recipe"] = final
        sel["log"].append({"stage": a.stage, "rule": "max mean selection macro-F1 over random_p2 + "
                                                     "sev_max_nmid", "grid_best": grid_best,
                           "final": final if a.stage == "s3long" else None})
    SEL.write_text(jdump(sel))
    print(jdump({k: v for k, v in sel.items() if k != "log" and not k.endswith("table")}))


# =========================================================================== bootstrap
def _preds(d):
    P = np.load(d / "preds.npz")
    return P["report_logits"].astype(np.float32).argmax(1), P["report_y"].astype(int), P["report_fid"].astype(int)


def _bal_from_files(cmf, w=None):
    """cmf: [files, 4, 4]; w: resample counts per file."""
    cm = (cmf * (w[:, None, None] if w is not None else 1)).sum(0)
    n = cm.sum(1)
    pres = n > 0
    return float((np.diag(cm)[pres] / n[pres]).mean())


def paired(dirs_a, dirs_b, seed=20261225):
    """Seed-mean paired difference (b - a) of report balanced accuracy with a 95% class-stratified
    recording bootstrap; all seeds share the same resample of recordings."""
    cms_a, cms_b, files = [], [], None
    for da, db in zip(dirs_a, dirs_b):
        pa, y, fa = _preds(da)
        pb, yb, fb = _preds(db)
        assert np.array_equal(y, yb) and np.array_equal(fa, fb)
        if files is None:
            files = np.unique(fa)
        idx = np.searchsorted(files, fa)
        flab = np.zeros(len(files), dtype=int)
        flab[idx] = y
        for p, store in ((pa, cms_a), (pb, cms_b)):
            cm = np.zeros((len(files), 4, 4))
            np.add.at(cm, (idx, y, p), 1)
            store.append(cm)
    point = np.mean([_bal_from_files(b) - _bal_from_files(a) for a, b in zip(cms_a, cms_b)])
    rng = np.random.default_rng(seed)
    boots = []
    groups = [np.where(flab == k)[0] for k in range(4)]
    for _ in range(N_BOOT):
        w = np.zeros(len(files))
        for g in groups:
            if len(g):
                np.add.at(w, rng.choice(g, len(g)), 1)
        boots.append(np.mean([_bal_from_files(b, w) - _bal_from_files(a, w) for a, b in zip(cms_a, cms_b)]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"diff_b_minus_a": float(point), "ci95": [float(lo), float(hi)], "seeds": len(cms_a),
            "recordings": int(len(files)), "measured": bool(lo > 0 or hi < 0),
            "meaningful": bool((lo > 0 or hi < 0) and abs(point) >= 0.01)}


def cmd_compare(a):
    jobs = find_jobs(a.runs)
    da = [jobs[f"{a.a}_s{s}"] for s in (0, 1, 2) if f"{a.a}_s{s}" in jobs]
    db = [jobs[f"{a.b}_s{s}"] for s in (0, 1, 2) if f"{a.b}_s{s}" in jobs]
    print(jdump(paired(da, db)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("summarize")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", default=str(FOLLOW / "analysis"))
    p = sub.add_parser("select")
    p.add_argument("--stage", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    a = ap.parse_args()
    {"summarize": cmd_summarize, "select": cmd_select, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
