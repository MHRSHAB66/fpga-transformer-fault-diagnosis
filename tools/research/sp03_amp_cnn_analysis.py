"""SP03 quick experiment: amplitude-aware CNN vs. Transformer (2x2 control), local analysis.

  T1  Transformer, tokens                    T2  Transformer, tokens + 8 standardized ln sigma
  C1  SP03 CNN N1, tokens                    C2  N1 + the same 8 features after GAP (N1amp)

Two protocols, never mixed in one table:
  sp03       original SP03 benchmark (tools/research/sp03_benchmark.py): checkpoint selected on the
             validation set that is also reported; noise = the cached fixed realizations
             (V4 definition, seed 20261218); gain = the 69-scenario SP03 suite and GRS.
  corrected  follow-up harness (sp03f_harness.py, protocol random_p2, recipe R0 = SP03 recipe):
             checkpoint selected on recordings carved from the training split, reported on the
             original validation set; noise and gain = the follow-up robustness suite. Plus the
             bear35 / imb35 confound hold-outs (models trained on their own splits).

    python -m tools.research.sp03_amp_cnn_analysis
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tools.research.sp03_benchmark import GRS_SCENARIOS, SNRS, cm_of, jdump, metrics_from_cm
from tools.research.sp03_report import boot_idx, file_cms

ROOT = Path(__file__).resolve().parents[2]
SP03_RUNS = ROOT / "artifacts" / "research" / "SP03_20261218" / "runs"
OUT = ROOT / "artifacts" / "research" / "SP03_FOLLOWUP" / "amplitude_aware_cnn"
CLASSES = ["normal", "imbalance", "misalignment", "bearing_fault"]
MODELS = ["T1", "T2", "C1", "C2"]
SP03_FAMILY = {"T1": "T1", "T2": "T2", "C1": "N1", "C2": "N1amp"}
SP03F_NAME = {"T1": "T1", "T2": "T1amp", "C1": "C1", "C2": "C1amp"}
SPECS = {"T1": "T:d=32,h=4,ff=64,L=1", "T2": "T:d=32,h=4,ff=64,L=1,amp=8", "C1": "CNN:N1",
         "C2": "CNN:N1,amp=8"}
CONTRASTS = {"amp_effect_transformer (T2-T1)": ("T2", "T1"), "amp_effect_cnn (C2-C1)": ("C2", "C1"),
             "arch_no_amp (T1-C1)": ("T1", "C1"), "arch_with_amp (T2-C2)": ("T2", "C2")}
CONDS = ["clean"] + [str(s) for s in SNRS]
KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "normal_recall", "false_alarm_rate"]


# --------------------------------------------------------------------------- loading
def _load(d):
    d = Path(d)
    return json.loads((d / "result.json").read_text()), dict(np.load(d / "preds.npz"))


def find(roots, name):
    for r in roots:
        hits = sorted(Path(r).glob(f"**/{name}/result.json"))
        if hits:
            return hits[0].parent
    return None


def sp03_runs(seed, split="random"):
    """model -> (result, preds) for the original-protocol runs of one seed / split."""
    roots = [SP03_RUNS, OUT / "runs"]
    out = {}
    for m, fam in SP03_FAMILY.items():
        d = find(roots, f"{fam}_{split}_s{seed}")
        if d is not None:
            out[m] = _load(d)
    return out


def sp03f_runs(protocol):
    out = {}
    for m, name in SP03F_NAME.items():
        d = find([OUT / "runs"], f"AC_{name}_R0_{protocol}_s42")
        if d is not None:
            out[m] = _load(d)
    return out


# --------------------------------------------------------------------------- statistics
def preds_by_condition(res, p, protocol):
    """(y, fid, {condition: window predictions}) on the reported set."""
    if protocol == "sp03":
        y, fid = p["sel_y"].astype(int), p["sel_fid"].astype(int)
        cond = {"clean": p["sel_logits"].argmax(1)}
        for i, s in enumerate(SNRS):
            cond[str(s)] = p["noise_pred"][i].astype(int)
    else:
        y, fid = p["report_y"].astype(int), p["report_fid"].astype(int)
        cond = {"clean": p["report_logits"].argmax(1)}
        for s in SNRS:
            if f"rob_white_{s}" in p:
                cond[str(s)] = p[f"rob_white_{s}"].astype(int)
    return y, fid, cond


def table_metrics(pred, y):
    m = metrics_from_cm(cm_of(pred, y))
    out = {k: m[k] for k in KEYS}
    out["recall"] = dict(zip(CLASSES, m["recall"]))
    return out


def paired_block(runs, protocol, n_boot):
    """Per-condition metrics plus the four contrasts and the interaction, each with a 95%
    recording-level paired bootstrap CI (stratified by class, identical resamples for all
    models)."""
    base = None
    P = {}
    for m, (res, p) in runs.items():
        y, fid, cond = preds_by_condition(res, p, protocol)
        if base is None:
            base = (y, fid)
        assert np.array_equal(base[0], y) and np.array_equal(base[1], fid), "reported sets differ"
        P[m] = cond
    y, fid = base
    files_lab = None
    cms = {}
    for m, cond in P.items():
        for c, pred in cond.items():
            cm, files_lab, _ = file_cms(pred, y, fid)
            cms[(m, c)] = cm
    idx = boot_idx(files_lab, n_boot)
    out = {"recordings": int(len(files_lab)), "windows": int(len(y)),
           "recordings_per_class": np.bincount(files_lab, minlength=4).tolist(), "conditions": {}}
    for c in CONDS:
        have = [m for m in MODELS if (m, c) in cms]
        if not have:
            continue
        block = {"models": {}, "contrasts": {}}
        bal = {}
        for m in have:
            cm = cms[(m, c)]
            block["models"][m] = table_metrics(P[m][c], y)
            bal[m] = np.array([metrics_from_cm(cm[b].sum(0))["balanced_accuracy"] for b in idx])
            block["models"][m]["balanced_accuracy_ci"] = [float(np.percentile(bal[m], 2.5)),
                                                          float(np.percentile(bal[m], 97.5))]
        pt = {m: block["models"][m]["balanced_accuracy"] for m in have}
        for name, (a, b) in CONTRASTS.items():
            if a in bal and b in bal:
                d = bal[a] - bal[b]
                block["contrasts"][name] = {"point": pt[a] - pt[b], "ci": [float(np.percentile(d, 2.5)),
                                                                          float(np.percentile(d, 97.5))]}
        if all(m in bal for m in MODELS):
            d = (bal["T2"] - bal["T1"]) - (bal["C2"] - bal["C1"])
            block["contrasts"]["interaction (T2-T1)-(C2-C1)"] = {
                "point": (pt["T2"] - pt["T1"]) - (pt["C2"] - pt["C1"]),
                "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
        out["conditions"][c] = block
    return out


def gain_summary_sp03(res):
    g = res.get("gain")
    if not isinstance(g, dict):
        return {"invariant": True}
    ba = {k: v["balanced_accuracy"] for k, v in g.items()}
    worst = min(ba, key=ba.get)
    kind = lambda k: g[k]["kind"]
    return {"invariant": False, "nominal_x1.0": ba["global_x1.0"],
            "grs": float(np.mean([ba[s] for s in GRS_SCENARIOS])),
            "worst": ba[worst], "worst_scenario": worst,
            "common_gain_min_0.5_to_2": min(v for k, v in ba.items() if kind(k) == "global"),
            "per_channel_logu_r2_min": min(v for k, v in ba.items() if kind(k) == "logu_r2.0"),
            "per_channel_logu_r1.25_min": min(v for k, v in ba.items() if kind(k) == "logu_r1.25"),
            "single_channel_min": min(v for k, v in ba.items() if kind(k) == "single_channel"),
            "mic_preamp_x0.5": ba["cal_mic_preamp_x0.5"], "all_accel_x2": ba["cal_accel_amp_x2"],
            "common_gain_curve": {k: ba[k] for k in ba if kind(k) == "global"}}


def gain_summary_sp03f(res):
    r = res.get("robust", {})
    ba = {k[5:]: v["balanced_accuracy"] for k, v in r.items() if k.startswith("gain_")}
    if not ba:
        return {"invariant": True}
    worst = min(ba, key=ba.get)
    return {"invariant": False, "scenarios": ba, "worst": ba[worst], "worst_scenario": worst,
            "common_gain_min": min(v for k, v in ba.items() if k.startswith("global")),
            "per_channel_min": min(v for k, v in ba.items() if k.startswith("logu")),
            "calibration_min": min(v for k, v in ba.items() if k.startswith("cal"))}


def meta_of(res):
    return {"params": res["params"], "best_epoch": res["best_epoch"], "epochs_run": res["epochs_run"],
            "train_seconds": res.get("train_seconds"), "total_seconds": res.get("total_seconds"),
            "device": res.get("device"), "evaluated_from": res.get("evaluated_from")}


def holdout_block(runs):
    out = {}
    for m, (res, p) in runs.items():
        rep = res["report"]
        y = p["report_y"].astype(int)
        pred = p["report_logits"].argmax(1)
        held = np.unique(y)
        dest = {CLASSES[k]: np.bincount(pred[y == k], minlength=4).tolist() for k in held}
        out[m] = {"report_recall_of_present_classes": {CLASSES[k]: rep["recall"][k] for k in held},
                  "report_balanced_accuracy": rep["balanced_accuracy"],
                  "predicted_class_counts": dest, "report_recordings": rep.get("recordings"),
                  "vote_errors": rep.get("vote_errors"), **meta_of(res)}
    return out


# --------------------------------------------------------------------------- figure
def noise_figure(S, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style = {"T1": ("#2a78d6", "--", "o"), "T2": ("#2a78d6", "-", "o"),
             "C1": ("#eb6834", "--", "s"), "C2": ("#eb6834", "-", "s")}
    label = {"T1": "T1 Transformer, tokens", "T2": "T2 Transformer, tokens + ln σ",
             "C1": "C1 CNN, tokens", "C2": "C2 CNN, tokens + ln σ"}
    panels = [("sp03_3seed", "Original SP03 protocol (3 seeds, mean ± sd)"),
              ("corrected_s42", "Corrected protocol random_p2 (seed 42, 95% CI)")]
    panels = [p for p in panels if p[0] in S["noise_curves"]]
    fig, axs = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.3), squeeze=False,
                            sharey=True)
    x = np.arange(len(CONDS))
    for ax, (key, title) in zip(axs[0], panels):
        cur = S["noise_curves"][key]
        for m in MODELS:
            if m not in cur:
                continue
            c, ls, mk = style[m]
            mu = np.array([cur[m][k]["mean"] for k in CONDS]) * 100
            lo = np.array([cur[m][k]["lo"] for k in CONDS]) * 100
            hi = np.array([cur[m][k]["hi"] for k in CONDS]) * 100
            ax.plot(x, mu, ls, color=c, marker=mk, ms=4, lw=1.8, label=label[m])
            ax.fill_between(x, lo, hi, color=c, alpha=0.12 if ls == "-" else 0.06, lw=0)
        ax.set_xticks(x, ["clean"] + [f"{s} dB" for s in SNRS])
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("white-noise SNR (no noise augmentation in training)")
    axs[0][0].set_ylabel("balanced accuracy (%)")
    axs[0][0].set_ylim(20, 101)
    axs[0][0].axhline(25, color="#999999", lw=0.8, ls=":")
    axs[0][-1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT / "analysis"))
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from tools.research.sp03f_models import cost
    S = {"models": {m: {"spec": SPECS[m], "sp03_family": SP03_FAMILY[m],
                        "sp03f_name": SP03F_NAME[m], **cost(SPECS[m])} for m in MODELS},
         "sp03": {}, "corrected": {}, "noise_curves": {}}
    # ---- original SP03 protocol
    per_seed = {}
    for seed in (42, 1, 2):
        runs = sp03_runs(seed)
        if len(runs) < 2:
            continue
        per_seed[seed] = runs
        S["sp03"][f"random_s{seed}"] = {
            "paired": paired_block(runs, "sp03", a.boot),
            "gain": {m: gain_summary_sp03(r) for m, (r, _) in runs.items()},
            "runs": {m: meta_of(r) for m, (r, _) in runs.items()}}
    if per_seed:                                   # seed means (models present in every seed)
        common = [m for m in MODELS if all(m in r for r in per_seed.values())]
        agg, curves = {}, {}
        for m in common:
            agg[m], curves[m] = {}, {}
            for c in CONDS:
                v = np.array([S["sp03"][f"random_s{s}"]["paired"]["conditions"][c]["models"][m]
                              ["balanced_accuracy"] for s in per_seed])
                agg[m][c] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
                             "values": v.tolist()}
                sd = agg[m][c]["sd"] or 0.0
                curves[m][c] = {"mean": float(v.mean()), "lo": float(v.mean() - sd), "hi": float(v.mean() + sd)}
            g = [S["sp03"][f"random_s{s}"]["gain"][m] for s in per_seed]
            if not g[0].get("invariant"):
                agg[m]["gain"] = {k: {"mean": float(np.mean([x[k] for x in g])),
                                      "sd": float(np.std([x[k] for x in g], ddof=1)) if len(g) > 1 else None}
                                  for k in ("grs", "worst", "common_gain_min_0.5_to_2",
                                            "per_channel_logu_r2_min", "mic_preamp_x0.5", "all_accel_x2")}
        con = {}
        for c in CONDS:
            con[c] = {}
            for name, (x, y) in list(CONTRASTS.items()) + [("interaction (T2-T1)-(C2-C1)", (None, None))]:
                if y is None:
                    if not all(m in agg for m in MODELS):
                        continue
                    v = [(agg["T2"][c]["values"][i] - agg["T1"][c]["values"][i])
                         - (agg["C2"][c]["values"][i] - agg["C1"][c]["values"][i]) for i in range(len(per_seed))]
                elif x in agg and y in agg:
                    v = [agg[x][c]["values"][i] - agg[y][c]["values"][i] for i in range(len(per_seed))]
                else:
                    continue
                con[c][name] = {"mean": float(np.mean(v)), "per_seed": v,
                                "same_sign_all_seeds": bool(all(t > 0 for t in v) or all(t < 0 for t in v))}
        S["sp03"]["seed_mean"] = {"seeds": list(per_seed), "models": common, "balanced_accuracy": agg,
                                  "contrasts": con}
        S["noise_curves"]["sp03_3seed"] = curves
    hold = {}
    for split in ("speed_mid", "sev_mid", "sev_max_nmid"):
        runs = sp03_runs(42, split)
        if runs:
            hold[split] = holdout_block(runs)
    S["sp03"]["holdout_s42"] = hold
    # ---- corrected protocol (follow-up harness)
    runs = sp03f_runs("random_p2")
    if len(runs) >= 2:
        pb = paired_block(runs, "corrected", a.boot)
        S["corrected"]["random_p2_s42"] = {"paired": pb,
                                           "gain": {m: gain_summary_sp03f(r) for m, (r, _) in runs.items()},
                                           "runs": {m: meta_of(r) for m, (r, _) in runs.items()}}
        S["noise_curves"]["corrected_s42"] = {
            m: {c: {"mean": pb["conditions"][c]["models"][m]["balanced_accuracy"],
                    "lo": pb["conditions"][c]["models"][m]["balanced_accuracy_ci"][0],
                    "hi": pb["conditions"][c]["models"][m]["balanced_accuracy_ci"][1]}
                for c in CONDS if c in pb["conditions"] and m in pb["conditions"][c]["models"]}
            for m in runs}
    for p in ("bear35", "imb35"):
        runs = sp03f_runs(p)
        if runs:
            S["corrected"][f"{p}_s42"] = holdout_block(runs)
    (out / "summary.json").write_text(jdump(S))
    # flat CSV: one row per protocol / seed / condition / model
    with open(out / "four_model_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["protocol", "run", "condition", "model"] + KEYS + [f"recall_{c}" for c in CLASSES]
                   + ["bal_acc_ci_lo", "bal_acc_ci_hi"])
        for proto in ("sp03", "corrected"):
            for run, blk in S[proto].items():
                if "paired" not in blk:
                    continue
                for c, cb in blk["paired"]["conditions"].items():
                    for m, v in cb["models"].items():
                        w.writerow([proto, run, c, m] + [v[k] for k in KEYS]
                                   + [v["recall"][k] for k in CLASSES] + v["balanced_accuracy_ci"])
    if S["noise_curves"]:
        noise_figure(S, out / "noise_robustness.png")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
