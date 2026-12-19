"""SP03 local analysis: statistics, tables, figures and sanity checks from Kaggle outputs.

Light work only (reads JSON / prediction files downloaded from the SP03 kernels).

    python -m tools.research.sp03_report --runs artifacts/research/SP03_20261218/runs \
        --out artifacts/research/SP03_20261218/analysis --t3 T3c
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tools.research.sp03_benchmark import (COMBINED, GLOBAL_GAINS, GRS_SCENARIOS, SNRS,
                                           SUMMARY_KEYS, cm_of, jdump, metrics_from_cm)

N_BOOT = 2000
SEED = 42
KEYS = ["accuracy", "balanced_accuracy", "macro_f1", "normal_recall", "false_alarm_rate",
        "fault_recall", "missed_fault_rate"]
SP02_REF = {"SP02_A_control_eval": 0.9818999579655318, "SP02_B_amplitude_eval": 0.9955443463640185}


# --------------------------------------------------------------------------- loading
class Job:
    def __init__(self, d, run):
        self.dir, self.run = d, run
        self.r = json.loads((d / "result.json").read_text())
        self.id = d.name
        self.p = dict(np.load(d / "preds.npz"))
        self.job = self.r["job"]
        self.neural = "family" in self.job
        h = d / "history.json"
        self.history = json.loads(h.read_text()) if h.exists() else []

    @property
    def model(self):
        if self.neural:
            name = self.job["family"]
            if self.id.startswith("SP02_"):
                name += "-SP02(30ep)"
            if self.job.get("noise_aug"):
                name += "+noise"
            return name
        name = f"{self.job['clf']}-{self.job['feat']}"
        return name + ("+noise" if self.job.get("noise_aug") else "")

    def sel_pred(self):
        return self.p["sel_logits"].argmax(1) if "sel_logits" in self.p else self.p["sel_pred"]

    def rep_pred(self):
        return self.p["report_logits"].argmax(1) if "report_logits" in self.p else self.p["report_pred"]


def load_runs(root):
    jobs = {}
    for run in sorted(Path(root).iterdir()):
        if not run.is_dir():
            continue
        for d in sorted(run.iterdir()):
            if (d / "result.json").exists():
                j = Job(d, run.name)
                jobs[j.id] = j
    return jobs


# --------------------------------------------------------------------------- statistics
def file_cms(pred, y, fid):
    files = np.unique(fid)
    pos = {f: i for i, f in enumerate(files)}
    cms = np.zeros((len(files), 4, 4), np.int64)
    np.add.at(cms, (np.vectorize(pos.get)(fid), y, pred), 1)
    labels = np.array([y[fid == f][0] for f in files])
    return cms, labels, files


def boot_idx(labels, n=N_BOOT):
    rng = np.random.default_rng(SEED)
    groups = [np.where(labels == k)[0] for k in range(4)]
    return [np.concatenate([rng.choice(g, len(g)) for g in groups if len(g)]) for _ in range(n)]


def ci_of(cms, idx, keys=KEYS):
    vals = {k: [] for k in keys}
    for b in idx:
        m = metrics_from_cm(cms[b].sum(0))
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in vals.items()}


def paired(cms_a, cms_b, idx, keys=KEYS):
    out = {}
    for k in keys:
        d = np.array([metrics_from_cm(cms_b[b].sum(0))[k] - metrics_from_cm(cms_a[b].sum(0))[k]
                      for b in idx])
        out[k] = {"point": metrics_from_cm(cms_b.sum(0))[k] - metrics_from_cm(cms_a.sum(0))[k],
                  "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
    return out


def mean_sd(vals):
    v = np.asarray(vals, float)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "n": int(len(v)), "values": v.tolist()}


# --------------------------------------------------------------------------- hardware (E6)
def hardware_table(jobs, t3):
    """Analytic per-window operation counts / storage. Not synthesis results."""
    from tools.research.sp02_amplitude import op_counts
    L, C = 256, 8
    pre = {"zscore_mac": 2 * 1024 * C, "zscore_isqrt_div": 2 * C, "aggregate_adds": 1024 * C,
           "note": "shared by every model below; measured on chip: V2-V1 post-route = 4,936 LUT"}
    fft_mult_per_ch = 256 + 2304 + 258 + 256 + 17          # Hann + real FFT + |X|^2 + ms + std.
    spec = {"mult": C * fft_mult_per_ch, "log10": 17 * C, "adds": C * (2700 + 128 + 256)}
    rows = {}
    t1 = op_counts(0)
    t2 = op_counts(8)
    rows["T1"] = {"params": 9492, "mac": t1["mac_total"], "nonlinear": {
        "exp(softmax)": t1["other"]["softmax_exp"], "LayerNorm elems": t1["other"]["layernorm_elems"],
        "GELU": t1["other"]["gelu"]}, "act_buffer_values": L * C + 4 * L * 32 + L,
        "measured": "post-route 31,734 LUT / 30,921 FF / 70.5 BRAM36 / 210 DSP (V1 system); "
                    "core+DMA 14.95 ms/window on the board; worst case 16.56 ms over 100k",
        "class": "MEASURED (FPGA)"}
    for fam in ("T2", t3):
        rows[fam] = {"params": 9620, "mac": t2["mac_total"], "nonlinear": {
            **rows["T1"]["nonlinear"], "log2 LUT (64 entries)": 8}, "act_buffer_values":
            rows["T1"]["act_buffer_values"] + 8, "measured": "none (estimate: T1 + 128 MAC)",
            "class": "ANALYTIC"}
    n1 = 256 * 16 * 8 * 7 + 128 * 32 * 16 * 5 + 64 * 32 * 32 * 5 + 32 * 4
    rows["N1"] = {"params": 8948, "mac": n1, "nonlinear": {"ReLU": 256 * 16 + 128 * 32 + 64 * 32},
                  "act_buffer_values": L * C + 256 * 16 + 128 * 32 + 64 * 32,
                  "line_buffer_values": 7 * 8 + 5 * 16 + 5 * 32, "measured": "none",
                  "class": "ANALYTIC"}
    rows["N2"] = {"params": 10269, "mac": 2048 * 5 + 5 * 4, "nonlinear": {"ReLU": 5},
                  "act_buffer_values": 2048 + 5, "measured": "none", "class": "ANALYTIC"}
    rows["LR-spec"] = {"params": 136 * 4 + 4 + 2 * 136, "mac": spec["mult"] + 136 * 4,
                       "nonlinear": {"log10": spec["log10"]}, "act_buffer_values": L * C + 129 * C * 2,
                       "measured": "none", "class": "ANALYTIC"}
    rows["LR-spec_amp"] = {**rows["LR-spec"], "params": 144 * 4 + 4 + 2 * 144,
                           "mac": spec["mult"] + 144 * 4,
                           "nonlinear": {"log10": spec["log10"], "log2 LUT": 8}}
    for feat in ("spec", "spec_amp", "amp"):
        jid = f"HGB_{feat}_random_s42"
        if jid in jobs:
            st = jobs[jid].r["model_stats"]
            rows[f"HGB-{feat}"] = {
                "params": st["total_nodes"], "mac": (spec["mult"] if feat != "amp" else 0),
                "comparisons_max": st["comparisons_per_window_max"], "trees": st["trees"],
                "total_nodes": st["total_nodes"], "max_depth": st["max_depth"],
                "storage_bytes": st["storage_bytes_estimate"],
                "nonlinear": {"log10": spec["log10"] if feat != "amp" else 0, "log2 LUT": 8 *
                              (feat != "spec")}, "act_buffer_values": (L * C + 129 * C * 2)
                if feat != "amp" else 8, "measured": "none", "class": "ANALYTIC"}
    for k, v in rows.items():
        bits = 10 if k.startswith(("T", "N", "LR")) else 32
        v.setdefault("storage_bytes", int(np.ceil(v["params"] * bits / 8)))
        # cycle estimate if the model gets the same 210 DSPs at 100 MHz with 50 % efficiency
        v["est_ms_at_210dsp_50pct"] = float(v["mac"] / (210 * 0.5) / 1e5) if v["mac"] else 0.0
    return {"preprocessing": pre, "spectral_features": spec, "models": rows,
            "deadline_ms": 20.48,
            "note": "MEASURED only for T1 (board/post-route). All other rows are analytic op "
                    "counts; est_ms is a naive MAC-throughput bound, not a synthesis result."}


# --------------------------------------------------------------------------- report
def run(args):
    out = Path(args.out)
    fig = out / "figures"
    fig.mkdir(parents=True, exist_ok=True)
    jobs = load_runs(args.runs)
    meta = None
    for run_dir in Path(args.runs).iterdir():
        if (run_dir / "cache_meta.json").exists():
            meta = json.loads((run_dir / "cache_meta.json").read_text())
            break
    S, checks = {}, {}
    files = meta["files"]
    t3 = args.t3

    # ------------- E1 clean benchmark (validation)
    def e1_jobs():
        sel = {}
        for j in jobs.values():
            if j.job["split"] != "random" or j.job.get("frac") or j.job.get("noise_aug"):
                continue
            sel.setdefault(j.model, {})[j.job["seed"]] = j
        return sel
    E1 = e1_jobs()
    ref = E1["T1"][42]
    y_ref, f_ref = ref.p["sel_y"].astype(int), ref.p["sel_fid"].astype(int)
    cms_ref, lab, fl = file_cms(ref.sel_pred(), y_ref, f_ref)
    idx = boot_idx(lab)
    e1 = {}
    for model, seeds in sorted(E1.items()):
        j = seeds.get(42) or next(iter(seeds.values()))
        assert np.array_equal(j.p["sel_y"], ref.p["sel_y"]) and np.array_equal(
            j.p["sel_fid"], ref.p["sel_fid"])
        cms, _, _ = file_cms(j.sel_pred(), y_ref, f_ref)
        m = metrics_from_cm(cms.sum(0))
        e1[model] = {"seed42": {k: m[k] for k in KEYS + ["precision", "recall", "f1", "confusion"]},
                     "ci": ci_of(cms, idx), "paired_vs_T1": paired(cms_ref, cms, idx),
                     "params": j.r.get("params"), "train_seconds": j.r.get("train_seconds",
                                                                         j.r.get("fit_seconds")),
                     "best_epoch": j.r.get("best_epoch"), "epochs_run": j.r.get("epochs_run"),
                     "seeds": sorted(seeds)}
        e1[model]["multi_seed"] = {k: mean_sd([metrics_from_cm(cm_of(
            s.sel_pred(), y_ref))[k] for s in seeds.values()]) for k in KEYS}
        nf = []
        for fi, f in enumerate(fl):
            if lab[fi] == 0:
                c = cms[fi]
                nf.append({"file": files[f]["path"], "normal_recall": float(c[0, 0] / c[0].sum()),
                           "predicted": c[0].tolist()})
        e1[model]["normal_files"] = nf
        acc_f = np.array([np.trace(c) / c.sum() for c in cms])
        worst = np.argsort(acc_f)[:5]
        e1[model]["worst_files"] = [{"file": files[fl[i]]["path"], "label": int(lab[i]),
                                     "accuracy": float(acc_f[i])} for i in worst]
    S["E1"] = e1

    # ------------- E2 noise
    e2 = {}
    for j in jobs.values():
        if j.job["split"] != "random" or j.job.get("frac") or "noise" not in j.r:
            continue
        if j.job["seed"] != 42 and not j.job.get("noise_aug"):
            continue
        curve = {"clean": {k: j.r["selection"][k] for k in KEYS}}
        for snr in SNRS:
            curve[str(snr)] = {k: j.r["noise"][str(snr)][k] for k in KEYS}
        worst = min(curve.values(), key=lambda m: m["balanced_accuracy"])
        e2[j.model] = {"curve": curve, "worst_balanced_accuracy": worst["balanced_accuracy"],
                       "worst_normal_recall": min(m["normal_recall"] for m in curve.values())}
    # multi-seed noise means
    for model, seeds in E1.items():
        if all("noise" in s.r for s in seeds.values()) and len(seeds) > 1:
            e2.setdefault(model, {})["multi_seed_balanced"] = {
                str(snr): mean_sd([s.r["noise"][str(snr)]["balanced_accuracy"] for s in
                                   seeds.values()]) for snr in SNRS}
    S["E2"] = e2

    # ------------- E3 gain
    e3 = {}
    for j in jobs.values():
        if isinstance(j.r.get("gain"), dict) and j.job["split"] == "random" and not j.job.get("frac"):
            if j.job["seed"] != 42 and not j.job.get("noise_aug"):
                continue
            g = j.r["gain"]
            kinds = {}
            for name, v in g.items():
                kinds.setdefault(v["kind"], []).append(v["balanced_accuracy"])
            e3[j.model] = {"nominal_balanced": j.r["selection"]["balanced_accuracy"],
                           "grs": j.r["grs"],
                           "worst_balanced": min(v["balanced_accuracy"] for v in g.values()),
                           "worst_scenario": min(g, key=lambda n: g[n]["balanced_accuracy"]),
                           "by_kind": {k: {"min": min(v), "mean": float(np.mean(v)), "max": max(v)}
                                       for k, v in kinds.items()},
                           "global": {f"{x}": g[f"global_x{x}"]["balanced_accuracy"]
                                      for x in GLOBAL_GAINS},
                           "global_normal_recall": {f"{x}": g[f"global_x{x}"]["normal_recall"]
                                                    for x in GLOBAL_GAINS},
                           "calibration": {n: {k: g[n][k] for k in KEYS} for n in g
                                           if g[n]["kind"] == "calibration"},
                           "single_channel": {n: g[n]["balanced_accuracy"] for n in g
                                              if g[n]["kind"] == "single_channel"}}
    for model, seeds in E1.items():
        if all(isinstance(s.r.get("gain"), dict) for s in seeds.values()) and len(seeds) > 1:
            e3.setdefault(model, {})["multi_seed_grs"] = mean_sd([s.r["grs"] for s in
                                                                 seeds.values()])
    S["E3"] = e3
    t3cands = {f: e3[f]["grs"] for f in ("T3a", "T3b", "T3c") if f in e3}
    S["T3_selection"] = {"rule": "highest GRS (mean validation balanced accuracy over "
                                 "GRS_SCENARIOS), pre-declared before results",
                         "grs": t3cands, "chosen": max(t3cands, key=t3cands.get) if t3cands else None,
                         "used_in_r2_r3": t3}

    # ------------- E4 generalization
    e4 = {}
    for j in jobs.values():
        if j.job["split"] in ("sev_mid", "sev_max_nmid", "speed_mid"):
            rp = j.rep_pred()
            y, fid = j.p["report_y"].astype(int), j.p["report_fid"].astype(int)
            cms, labs, _ = file_cms(rp, y, fid)
            m = metrics_from_cm(cms.sum(0))
            e4.setdefault(j.job["split"], {})[j.model] = {
                "report": {k: m[k] for k in KEYS + ["recall", "confusion"]},
                "report_ci": ci_of(cms, boot_idx(labs), ["balanced_accuracy", "macro_f1",
                                                         "normal_recall"]),
                "selection": {k: j.r["selection"][k] for k in KEYS},
                "train_files": j.r["train_files"], "train_windows": j.r["train_windows"],
                "report_files_per_class": np.bincount(labs, minlength=4).tolist(),
                "report_windows": int(len(y))}
    S["E4"] = e4

    # ------------- E5 data efficiency
    e5 = {}
    for j in jobs.values():
        if j.job["split"] == "random" and (j.job.get("frac") or (j.job["seed"] in (42, 1, 2)
                                                                and not j.job.get("noise_aug"))):
            frac = j.job.get("frac", 1.0)
            if frac == 1.0 and j.id.startswith("SP02_"):
                continue
            m = j.r["selection"]
            e5.setdefault(j.model, {}).setdefault(str(frac), []).append({
                "seed": j.job.get("subset_seed", j.job["seed"]), "train_files": j.r["train_files"],
                "train_windows": j.r["train_windows"],
                "seconds": j.r.get("train_seconds", j.r.get("fit_seconds")),
                **{k: m[k] for k in KEYS}})
    S["E5"] = {mdl: {fr: {"runs": v, "balanced": mean_sd([r["balanced_accuracy"] for r in v]),
                          "normal_recall": mean_sd([r["normal_recall"] for r in v]),
                          "train_files": int(np.mean([r["train_files"] for r in v])),
                          "train_windows": int(np.mean([r["train_windows"] for r in v])),
                          "seconds": float(np.mean([r["seconds"] for r in v]))}
                     for fr, v in d.items()} for mdl, d in e5.items()}

    # ------------- E7 combined
    S["E7"] = {j.model: j.r["combined"] for j in jobs.values()
               if j.job["split"] == "random" and not j.job.get("frac") and j.job["seed"] == 42
               and "combined" in j.r}

    # ------------- E6 hardware
    S["E6"] = hardware_table(jobs, t3)

    # ------------- sanity checks
    for jid, ref_acc in SP02_REF.items():
        if jid in jobs:
            got = jobs[jid].r["selection"]["accuracy"]
            checks[f"{jid}_reproduces_SP02_val_accuracy_absdiff"] = abs(got - ref_acc)
            checks[f"{jid}_reproduces_SP02"] = abs(got - ref_acc) < 1e-4
    checks["cache_has_no_test_split"] = {f["split"] for f in files} == {"train", "val"}
    checks["cache_files_1365_195"] = (sum(f["split"] == "train" for f in files) == 1365
                                      and sum(f["split"] == "val" for f in files) == 195)
    checks["no_debug_limit"] = not meta.get("debug_max_files_per_class")
    rec = []
    for j in jobs.values():
        m = metrics_from_cm(cm_of(j.sel_pred().astype(int), j.p["sel_y"].astype(int)))
        rec.append(abs(m["balanced_accuracy"] - j.r["selection"]["balanced_accuracy"]) < 1e-12)
    checks["all_selection_metrics_recomputed_equal"] = all(rec)
    checks["jobs_loaded"] = len(jobs)
    fails = []
    for run_dir in Path(args.runs).iterdir():
        fails += [p.name for p in run_dir.glob("FAILED_*")]
    checks["failed_jobs"] = fails
    checks["no_failed_jobs"] = not fails
    checks["ALL_BOOLEAN_CHECKS_PASS"] = all(v for v in checks.values() if isinstance(v, bool))
    (out / "sanity_checks.json").write_text(jdump(checks))
    (out / "summary.json").write_text(jdump(S))
    tables(S, out)
    figures(S, jobs, fig, t3)
    print(jdump(checks))


# --------------------------------------------------------------------------- tables
def tables(S, out):
    rows = ["model,seeds,accuracy,balanced_accuracy,bal_ci_lo,bal_ci_hi,macro_f1,normal_recall,"
            "nrec_ci_lo,nrec_ci_hi,false_alarm_rate,fault_recall,missed_fault_rate,"
            "bal_mean_seeds,bal_sd_seeds,nrec_mean_seeds,nrec_sd_seeds,params,train_seconds"]
    for m, v in S["E1"].items():
        s, ms = v["seed42"], v["multi_seed"]
        rows.append(",".join(str(x) for x in [
            m, len(v["seeds"]), f"{s['accuracy']:.5f}", f"{s['balanced_accuracy']:.5f}",
            f"{v['ci']['balanced_accuracy'][0]:.5f}", f"{v['ci']['balanced_accuracy'][1]:.5f}",
            f"{s['macro_f1']:.5f}", f"{s['normal_recall']:.5f}",
            f"{v['ci']['normal_recall'][0]:.5f}", f"{v['ci']['normal_recall'][1]:.5f}",
            f"{s['false_alarm_rate']:.5f}", f"{s['fault_recall']:.5f}",
            f"{s['missed_fault_rate']:.5f}", f"{ms['balanced_accuracy']['mean']:.5f}",
            ms["balanced_accuracy"]["sd"], f"{ms['normal_recall']['mean']:.5f}",
            ms["normal_recall"]["sd"], v["params"], v["train_seconds"]]))
    (out / "E1_clean.csv").write_text("\n".join(rows) + "\n")
    rows = ["model,condition," + ",".join(KEYS)]
    for m, v in S["E2"].items():
        for c, mm in v.get("curve", {}).items():
            rows.append(f"{m},{c}," + ",".join(f"{mm[k]:.5f}" for k in KEYS))
    (out / "E2_noise.csv").write_text("\n".join(rows) + "\n")
    rows = ["model,nominal_balanced,grs,worst_balanced,worst_scenario," + ",".join(
        f"global_x{g}" for g in GLOBAL_GAINS)]
    for m, v in S["E3"].items():
        if "grs" in v:
            rows.append(",".join([m, f"{v['nominal_balanced']:.5f}", f"{v['grs']:.5f}",
                                  f"{v['worst_balanced']:.5f}", v["worst_scenario"]]
                                 + [f"{v['global'][str(g)]:.5f}" for g in GLOBAL_GAINS]))
    (out / "E3_gain.csv").write_text("\n".join(rows) + "\n")
    rows = ["split,model,train_files,report_windows,accuracy,balanced_accuracy,bal_ci_lo,bal_ci_hi,"
            "macro_f1,normal_recall,false_alarm_rate,fault_recall,recall_N,recall_I,recall_M,recall_B"]
    for sp, d in S["E4"].items():
        for m, v in d.items():
            r = v["report"]
            rows.append(",".join([sp, m, str(v["train_files"]), str(v["report_windows"])]
                                 + [f"{r[k]:.5f}" for k in ("accuracy", "balanced_accuracy")]
                                 + [f"{x:.5f}" for x in v["report_ci"]["balanced_accuracy"]]
                                 + [f"{r[k]:.5f}" for k in ("macro_f1", "normal_recall",
                                                            "false_alarm_rate", "fault_recall")]
                                 + [f"{x:.5f}" for x in r["recall"]]))
    (out / "E4_generalization.csv").write_text("\n".join(rows) + "\n")
    rows = ["model,fraction,runs,train_files,train_windows,balanced_mean,balanced_sd,"
            "normal_recall_mean,normal_recall_sd,seconds_mean"]
    for m, d in S["E5"].items():
        for fr, v in sorted(d.items(), key=lambda kv: float(kv[0])):
            rows.append(",".join(str(x) for x in [
                m, fr, len(v["runs"]), v["train_files"], v["train_windows"],
                f"{v['balanced']['mean']:.5f}", v["balanced"]["sd"],
                f"{v['normal_recall']['mean']:.5f}", v["normal_recall"]["sd"],
                f"{v['seconds']:.1f}"]))
    (out / "E5_data_efficiency.csv").write_text("\n".join(rows) + "\n")
    rows = ["model,class,params,storage_bytes,mac_per_window,est_ms_at_210dsp_50pct,"
            "act_buffer_values,nonlinear,measured"]
    for m, v in S["E6"]["models"].items():
        rows.append(",".join([m, v["class"], str(v["params"]), str(v["storage_bytes"]),
                              str(v["mac"]), f"{v['est_ms_at_210dsp_50pct']:.3f}",
                              str(v["act_buffer_values"]),
                              ";".join(f"{k}={x}" for k, x in v["nonlinear"].items()),
                              v["measured"].replace(",", "")]))
    (out / "E6_hardware.csv").write_text("\n".join(rows) + "\n")


# --------------------------------------------------------------------------- figures
COL = {"T1": "#2a78d6", "T2": "#eb6834", "T3a": "#1baf7a", "T3b": "#e34948", "T3c": "#e87ba4",
       "N1": "#eda100", "N2": "#8a8984", "LR": "#008300", "HGB": "#6250d6"}
# Representative models drawn in the line figures (every model is in the CSV tables).
REP = ["T1", "T2", "T3a", "T3b", "T3c", "N1", "LR-spec", "LR-spec_amp", "HGB-spec", "HGB-spec_amp"]


def _base(model):
    return model.split("+")[0].replace("-SP02(30ep)", "")


def colour(model):
    b = _base(model)
    for k in ("LR", "HGB"):
        if b.startswith(k):
            return COL[k]
    return COL.get(b, "#52514e")


def style(model):
    """(colour, linestyle, marker): colour = model, line/marker = feature set."""
    b = _base(model)
    if b.endswith("-spec_amp"):
        return colour(model), "--", "s"
    if b.endswith("-amp"):
        return colour(model), ":", "^"
    return colour(model), "-", "o"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 220, "font.size": 8.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e0", "grid.linewidth": 0.6,
                         "axes.edgecolor": "#8a8984", "legend.frameon": False,
                         "lines.linewidth": 1.4})
    return plt


def figures(S, jobs, fig, t3):
    plt = _plt()
    E1 = S["E1"]
    order = sorted(E1, key=lambda m: E1[m]["seed42"]["balanced_accuracy"])
    # 1 clean comparison
    f, axs = plt.subplots(1, 3, figsize=(13, 0.32 * len(order) + 1.6), sharey=True)
    y = np.arange(len(order))
    lims = {"balanced_accuracy": (94.0, 100.4), "normal_recall": (84.0, 100.6),
            "false_alarm_rate": (-0.6, 16.0)}
    for a, k, t in zip(axs, ("balanced_accuracy", "normal_recall", "false_alarm_rate"),
                       ("balanced accuracy", "Normal recall", "false-alarm rate")):
        lo, hi = lims[k]
        for i, m in enumerate(order):
            v = E1[m]
            val = v["seed42"][k] * 100
            if lo <= val <= hi:
                a.hlines(i, max(v["ci"][k][0] * 100, lo), min(v["ci"][k][1] * 100, hi),
                         color="#c3c2b7", lw=2)
                a.plot(val, i, "o", color=colour(m), ms=6)
                ms = v["multi_seed"][k]
                if ms["n"] > 1:
                    a.plot(min(max(ms["mean"] * 100, lo), hi), i, "D", mfc="white",
                           mec=colour(m), ms=5)
            else:                                    # off-scale: pin to the edge, print value
                edge = lo if val < lo else hi
                a.plot(edge, i, "<" if val < lo else ">", color=colour(m), ms=6)
                a.text(edge + (0.02 if val < lo else -0.02) * (hi - lo), i + 0.3,
                       f"{val:.1f} (off scale)", fontsize=6.5, color="#52514e",
                       ha="left" if val < lo else "right")
        a.set_xlim(lo, hi)
        a.set_title(t + " (%)", loc="left")
    axs[0].set_yticks(y, order)
    axs[1].plot([], [], "o", color="#52514e", label="seed 42 (bar: 95% file-bootstrap CI)")
    axs[1].plot([], [], "D", mfc="white", mec="#52514e", label="mean over seeds")
    axs[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(0.0, -0.06), ncol=2)
    f.suptitle("E1 — clean validation performance (195 files, 47,580 windows)", x=0.01,
               ha="left", fontsize=9.5)
    f.tight_layout()
    f.savefig(fig / "fig01_clean_comparison.png")
    plt.close(f)
    # 2 noise
    E2 = S["E2"]
    xs = ["clean"] + [str(s) for s in SNRS]
    xl = ["clean"] + [f"{s} dB" for s in SNRS]
    f, axs = plt.subplots(2, 3, figsize=(13, 7.2), sharex=True)
    for row, pick in enumerate((lambda m: m in REP,
                                lambda m: m.endswith("+noise"))):
        for m, v in sorted(E2.items()):
            if "curve" not in v or not pick(m):
                continue
            c, ls, mk = style(m)
            for a, k in zip(axs[row], ("balanced_accuracy", "normal_recall", "false_alarm_rate")):
                a.plot(range(len(xs)), [v["curve"][x][k] * 100 for x in xs], ls, color=c,
                       marker=mk, ms=3.5, label=m)
        axs[row, 0].legend(fontsize=6.5, ncol=2, loc="lower left")
        axs[row, 0].set_ylabel(["trained on clean data", "noise-augmented training"][row])
    for a, t in zip(axs[0], ("balanced accuracy (%)", "Normal recall (%)", "false-alarm rate (%)")):
        a.set_title(t, loc="left")
    for a in axs[1]:
        a.set_xticks(range(len(xs)), xl, rotation=30)
    f.suptitle("E2 — synthetic white-noise robustness (V4 definition; identical noisy validation "
               "windows for every model; seed 42)", x=0.01, ha="left", fontsize=9.5)
    f.tight_layout()
    f.savefig(fig / "fig02_noise_robustness.png")
    plt.close(f)
    # 3 gain
    E3 = S["E3"]
    f, axs = plt.subplots(1, 2, figsize=(12, 3.8))
    inv = [m for m in E1 if m in ("T1", "N1", "LR-spec", "HGB-spec")]
    for m, v in sorted(E3.items()):
        if "global" not in v or "SP02" in m:
            continue
        if m.endswith("+noise"):
            continue
        c, ls, mk = style(m)
        axs[0].plot(GLOBAL_GAINS, [v["global"][str(g)] * 100 for g in GLOBAL_GAINS], ls,
                    color=c, marker=mk, ms=3.5, label=m)
        axs[1].plot(GLOBAL_GAINS, [v["global_normal_recall"][str(g)] * 100 for g in GLOBAL_GAINS],
                    ls, color=c, marker=mk, ms=3.5, label=m)
    for m in inv:
        for a, k in zip(axs, ("balanced_accuracy", "normal_recall")):
            a.axhline(E1[m]["seed42"][k] * 100, color=colour(m), lw=0.8, ls=":")
    for a, t in zip(axs, ("balanced accuracy (%)", "Normal recall (%)")):
        a.set_xscale("log")
        a.set_xticks(GLOBAL_GAINS, [f"{g:g}" for g in GLOBAL_GAINS])
        a.minorticks_off()
        a.set_xlabel("common gain on all 8 channels (applied before preprocessing)")
        a.set_title(t, loc="left")
    axs[0].legend(fontsize=6, ncol=2)
    f.suptitle("E3 — sensor-gain robustness of amplitude-using models (thin dotted horizontal: "
               "gain-invariant T1 / N1 / spectral-only models)",
               x=0.01, ha="left", fontsize=9.5)
    f.tight_layout()
    f.savefig(fig / "fig03_gain_robustness.png")
    plt.close(f)
    # 4 generalization
    E4 = S["E4"]
    splits = [s for s in ("sev_mid", "sev_max_nmid", "speed_mid") if s in E4]
    if splits:
        models = sorted({m for s in splits for m in E4[s]})
        f, axs = plt.subplots(1, 2, figsize=(12, 3.8))
        w = 0.8 / len(models)
        for i, m in enumerate(models):
            for a, k in zip(axs, ("balanced_accuracy", "normal_recall")):
                vals = [E4[s][m]["report"][k] * 100 if m in E4[s] else np.nan for s in splits]
                a.bar(np.arange(len(splits)) + (i - len(models) / 2 + 0.5) * w, vals, w * 0.9,
                      color=colour(m), label=m)
        for a, t in zip(axs, ("balanced accuracy (%)", "Normal recall (%)")):
            a.set_xticks(range(len(splits)), splits)
            a.set_title(t + " on the held-out group", loc="left")
        axs[0].legend(fontsize=6, ncol=2)
        f.suptitle("E4 — unseen severity / speed band (train+validation pool only; selection on a "
                   "separate held-out level)", x=0.01, ha="left", fontsize=9.5)
        f.tight_layout()
        f.savefig(fig / "fig04_generalization.png")
        plt.close(f)
    # 5 data efficiency
    E5 = S["E5"]
    f, axs = plt.subplots(1, 3, figsize=(13, 3.6))
    for m, d in sorted(E5.items()):
        if len(d) < 2:
            continue
        fr = sorted(d, key=float)
        xf = [d[x]["train_files"] for x in fr]
        c, ls, mk = style(m)
        for a, xv in zip(axs, (xf, [d[x]["seconds"] for x in fr], None)):
            if xv is None:
                continue
            a.errorbar(xv, [d[x]["balanced"]["mean"] * 100 for x in fr],
                       yerr=[(d[x]["balanced"]["sd"] or 0) * 100 for x in fr], color=c, ls=ls,
                       marker=mk, ms=3.5, capsize=2, label=m)
        axs[2].errorbar(xf, [d[x]["normal_recall"]["mean"] * 100 for x in fr],
                        yerr=[(d[x]["normal_recall"]["sd"] or 0) * 100 for x in fr],
                        color=c, ls=ls, marker=mk, ms=3.5, capsize=2, label=m)
    axs[0].set_xscale("log")
    axs[1].set_xscale("log")
    axs[2].set_xscale("log")
    axs[0].set_xlabel("training files (class-stratified subsets)")
    axs[1].set_xlabel("training time (s, Kaggle; GPU shared by 2 jobs)")
    axs[2].set_xlabel("training files")
    axs[0].set_title("balanced accuracy (%)", loc="left")
    axs[1].set_title("balanced accuracy vs training time", loc="left")
    axs[2].set_title("Normal recall (%)", loc="left")
    axs[0].legend(fontsize=6)
    f.suptitle("E5 — data efficiency (validation fixed; mean ± sd over subset seeds)", x=0.01,
               ha="left", fontsize=9.5)
    f.tight_layout()
    f.savefig(fig / "fig05_data_efficiency.png")
    plt.close(f)
    # 6/7/8 cost plots
    HW = S["E6"]["models"]

    def hw_of(m):
        base = m.replace("-SP02(30ep)", "").replace("+noise", "")
        if base.startswith("T3"):
            base = base if base in HW else "T2"
        return HW.get(base)
    f, axs = plt.subplots(1, 2, figsize=(12, 4))
    for m, v in E1.items():
        h = hw_of(m)
        if not h or "SP02" in m:
            continue
        mac = max(h["mac"], 1) + h.get("comparisons_max", 0)
        c, _, mk = style(m)
        axs[0].plot(mac, v["seed42"]["balanced_accuracy"] * 100, mk, color=c, ms=7, label=m,
                    mec="white", mew=0.8)
        rob = S["E2"].get(m, {}).get("curve", {}).get("0", {}).get("balanced_accuracy")
        if rob is not None:
            axs[1].plot(mac, rob * 100, mk, color=c, ms=7, mec="white", mew=0.8)
    axs[0].set_ylim(94, 100.4)
    axs[0].text(0.01, 0.02, "off scale (< 94 %): " + ", ".join(
        f"{m} {E1[m]['seed42']['balanced_accuracy'] * 100:.1f}" for m in E1
        if E1[m]["seed42"]["balanced_accuracy"] < 0.94 and "SP02" not in m),
        transform=axs[0].transAxes, fontsize=6.5, color="#52514e")
    axs[0].legend(fontsize=6.5, ncol=2, loc="lower right")
    for a, t in zip(axs, ("clean balanced accuracy (%)", "balanced accuracy at 0 dB SNR (%)")):
        a.set_xscale("log")
        a.set_xlabel("arithmetic per window (MAC + tree comparisons; analytic, incl. FFT features)")
        a.set_title(t, loc="left")
    f.suptitle("Accuracy (left) and noise robustness (right) versus analytic compute (T1 is the only "
               "model with measured FPGA results)", x=0.01, ha="left", fontsize=9.5)
    f.tight_layout()
    f.savefig(fig / "fig06_07_accuracy_robustness_vs_cost.png")
    plt.close(f)
    f, axs = plt.subplots(1, 2, figsize=(12, 3.6))
    names = list(HW)
    axs[0].barh(names, [HW[n]["storage_bytes"] / 1024 for n in names],
                color=[colour(n) for n in names])
    axs[0].set_xlabel("model storage (KiB; INT10 weights or 12 B/tree node)")
    axs[1].barh(names, [HW[n]["act_buffer_values"] / 1000 for n in names],
                color=[colour(n) for n in names])
    axs[1].set_xlabel("peak intermediate values per window (thousands, analytic)")
    f.suptitle("Parameters/storage and intermediate memory (analytic)", x=0.01, ha="left",
               fontsize=9.5)
    f.tight_layout()
    f.savefig(fig / "fig08_memory.png")
    plt.close(f)
    # 9 paired differences vs T1
    f, axs = plt.subplots(1, 2, figsize=(12, 0.3 * len(E1) + 1.6), sharey=True)
    ms = [m for m in order if m != "T1"]
    for a, k, t in zip(axs, ("balanced_accuracy", "normal_recall"),
                       ("balanced accuracy", "Normal recall")):
        for i, m in enumerate(ms):
            d = E1[m]["paired_vs_T1"][k]
            a.hlines(i, d["ci"][0] * 100, d["ci"][1] * 100, color="#c3c2b7", lw=2)
            a.plot(d["point"] * 100, i, "o", color=colour(m), ms=6)
        a.axvline(0, color="#52514e", lw=0.8)
        a.set_title(f"{t}: model − T1 (pp), paired file bootstrap, seed 42", loc="left")
    axs[0].set_yticks(range(len(ms)), ms)
    f.tight_layout()
    f.savefig(fig / "fig09_paired_vs_T1.png")
    plt.close(f)
    # 10 summary heatmap
    conds, rows = [], {}
    cand = [m for m in E1 if "SP02" not in m]
    for m in cand:
        rows[m] = {}
        rows[m]["clean"] = E1[m]["seed42"]["balanced_accuracy"]
        for snr in ("10", "0"):
            c = S["E2"].get(m, {}).get("curve", {}).get(snr)
            rows[m][f"noise {snr} dB"] = c["balanced_accuracy"] if c else np.nan
        g = S["E3"].get(m, {})
        rows[m]["gain GRS"] = g.get("grs", E1[m]["seed42"]["balanced_accuracy"])
        rows[m]["gain worst"] = g.get("worst_balanced", E1[m]["seed42"]["balanced_accuracy"])
        for sp in ("sev_mid", "sev_max_nmid", "speed_mid"):
            v = S["E4"].get(sp, {}).get(m)
            rows[m][sp] = v["report"]["balanced_accuracy"] if v else np.nan
        d5 = S["E5"].get(m, {}).get("0.05")
        rows[m]["5% data"] = d5["balanced"]["mean"] if d5 else np.nan
    conds = list(next(iter(rows.values())))
    M = np.array([[rows[m][c] for c in conds] for m in cand]) * 100
    f, a = plt.subplots(figsize=(1.0 * len(conds) + 3, 0.36 * len(cand) + 1.5))
    im = a.imshow(M, cmap="Blues", vmin=np.nanmin(M), vmax=100, aspect="auto")
    for i in range(len(cand)):
        for j in range(len(conds)):
            if np.isnan(M[i, j]):
                continue
            best = np.nanmax(M[:, j])
            a.text(j, i, f"{M[i, j]:.1f}" + ("★" if M[i, j] == best else ""), ha="center",
                   va="center", fontsize=6.5, color="white" if M[i, j] > 90 else "#0b0b0b")
    a.set_xticks(range(len(conds)), conds, rotation=30, ha="right")
    a.set_yticks(range(len(cand)), cand)
    a.grid(False)
    f.colorbar(im, ax=a, shrink=0.8, label="balanced accuracy (%)")
    a.set_title("Best model per condition (★), seed 42; validation or held-out group", loc="left")
    f.tight_layout()
    f.savefig(fig / "fig10_summary_best_per_condition.png")
    plt.close(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t3", default="T3c")
    run(ap.parse_args())


if __name__ == "__main__":
    main()
