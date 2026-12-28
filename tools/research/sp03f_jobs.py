"""SP03 follow-up job sets (see preregistration.json). Stages that depend on earlier choices read
artifacts/research/SP03_FOLLOWUP/selections.json, written by sp03f_analysis.py from
selection-set metrics only, by the pre-registered rules."""
from __future__ import annotations

import json
from pathlib import Path

SEL = Path(__file__).resolve().parents[2] / "artifacts" / "research" / "SP03_FOLLOWUP" / "selections.json"
MODELS = {"T1": "T:d=32,h=4,ff=64,L=1", "T2": "T:d=32,h=4,ff=64,L=2", "T3": "T:d=64,h=4,ff=128,L=1",
          "T4": "T:d=32,h=4,ff=64,L=4", "T6": "T:d=32,h=4,ff=64,L=1,embed=conv7",
          "H1": "T:d=32,h=4,ff=64,L=1,embed=stem", "H2": "CNNATT:N1", "C1": "CNN:N1",
          "C2": "CNN:w=32,64,64", "C3": "DCNN:c=32,n=6", "M1": "TOKMLP:d=32"}
FAMILY = {"T1": "transformer", "T2": "transformer", "T3": "transformer", "T4": "transformer",
          "T6": "transformer", "H1": "hybrid", "H2": "hybrid", "C1": "cnn", "C2": "cnn", "C3": "cnn",
          "M1": "mlp"}
PRIMARY = ["speed_mid", "sev_mid", "sev_max_nmid"]
SCREEN = ["random_p2"] + PRIMARY
COST = {"T1": 3, "T2": 5, "T3": 6, "T4": 9, "T6": 3, "H1": 1.5, "H2": 1.2, "C1": 1, "C2": 1.5,
        "C3": 2.5, "M1": 1}
ABLATIONS = {"A_attn": "T:d=32,h=4,ff=64,L=1", "A_none": "T:d=32,h=4,ff=64,L=1,mixer=none",
             "A_tokmlp": "T:d=32,h=4,ff=64,L=1,mixer=tokmlp",
             "A_local8": "T:d=32,h=4,ff=64,L=1,mixer=local8",
             "A_local32": "T:d=32,h=4,ff=64,L=1,mixer=local32",
             "A_relbias": "T:d=32,h=4,ff=64,L=1,mixer=relbias,pe=none",
             "A_nope": "T:d=32,h=4,ff=64,L=1,pe=none", "A_learnpe": "T:d=32,h=4,ff=64,L=1,pe=learned",
             "A_conv7": "T:d=32,h=4,ff=64,L=1,embed=conv7",
             "A_conv7_nope": "T:d=32,h=4,ff=64,L=1,embed=conv7,pe=none"}


def J(jid, model, protocol, seed, cost=1.0, **kw):
    return {"id": jid, "model": model, "protocol": protocol, "seed": seed, "cost": cost, **kw}


def recipe(lr, wd, epochs=40):
    return {"base": "R1", "lr": lr, "wd": wd, "epochs": epochs}


def s1():
    jobs = [{"id": "S1_dupcheck", "kind": "dupcheck", "seed": 0, "cost": 0.5}]
    for m in ("T1", "C1"):
        jobs.append(J(f"S1_parity_{m}_R0_sp03_s42", MODELS[m], "random_sp03", 42, COST[m] * 2, recipe="R0"))
        jobs.append(J(f"S1_B0_{m}_R0_p2_s42", MODELS[m], "random_p2", 42, COST[m] * 2, recipe="R0"))
        for mode in ("recording", "window"):
            jobs.append(J(f"S1_shuffle{mode}_{m}_p2_s0", MODELS[m], "random_p2", 0, COST[m] * 0.4,
                          recipe={"base": "R1", "epochs": 15}, label_shuffle=mode))
    return jobs


def s2():
    return [J(f"S2_{m}_{p}_s0", spec, p, 0, COST[m]) for m, spec in MODELS.items() for p in SCREEN]


def s3(sel):
    """Equal-budget grid for every tuned family (+ underfitting diagnostics: R0 / R1_long)."""
    jobs = []
    tuned = {"T1": "T1", "Tbest": sel["best"]["transformer"], "Hbest": sel["best"]["hybrid"],
             "Cbest": sel["best"]["cnn"], "M1": "M1"}
    for tag, m in tuned.items():
        for lr in (5e-4, 1e-3, 2e-3):
            for wd in (0.01, 0.1):
                for p in ("random_p2", "sev_max_nmid"):
                    jobs.append(J(f"S3_{tag}-{m}_lr{lr}_wd{wd}_{p}_s0", MODELS[m], p, 0, COST[m],
                                  recipe=recipe(lr, wd), family_tag=tag))
        for p in ("random_p2", "sev_max_nmid"):     # amendment A1: R0 is a candidate for every family
            jobs.append(J(f"S3_{tag}-{m}_R0_{p}_s0", MODELS[m], p, 0, COST[m] * 4, recipe="R0",
                          family_tag=tag))
    for m in ("T1", "T2", "T3"):                    # underfitting diagnostics (not candidates)
        for p in ("random_p2", "sev_max_nmid"):
            if m != "T1":
                jobs.append(J(f"S3u_{m}_R0_{p}_s0", MODELS[m], p, 0, COST[m] * 4, recipe="R0"))
            jobs.append(J(f"S3u_{m}_R1long_{p}_s0", MODELS[m], p, 0, COST[m] * 3,
                          recipe={"base": "R1", "epochs": 120}))
    return jobs


def s3_long(sel):
    """Seventh configuration per family: its best grid point at 120 epochs."""
    jobs = []
    for tag, r in sel["grid_best"].items():
        m = r["model"]
        for p in ("random_p2", "sev_max_nmid"):
            jobs.append(J(f"S3_{tag}-{m}_lr{r['lr']}_wd{r['wd']}_e120_{p}_s0", MODELS[m], p, 0, COST[m] * 3,
                          recipe=recipe(r["lr"], r["wd"], 120), family_tag=tag))
    return jobs


def s5_screen(sel):
    """D1 window length and D2 aggregation, seed 0, recipe R1 (pre-registered)."""
    jobs = []
    cb, hb, tb = sel["best"]["cnn"], sel["best"]["hybrid"], sel["best"]["transformer"]
    long_t = "H1" if hb != "H1" else "H2"            # amendment A2: stem Transformer for long windows
    for W in (256, 512, 1024, 2048, 4096, 8192):
        for p in ("speed_mid", "sev_max_nmid"):
            for m in (cb, hb, long_t):
                jobs.append(J(f"D1_{m}_W{W}_{p}_s0", MODELS[m], p, 0, COST[m] * W / 1024 * 2, window=W))
            if W <= 2048:
                jobs.append(J(f"D1_{tb}_W{W}_{p}_s0", MODELS[tb], p, 0, COST[tb] * (W / 1024) ** 2 * 2, window=W))
    for f in (1, 2, 8):                              # factor 4 = the D1 W=1024 jobs
        for p in ("speed_mid", "sev_max_nmid"):
            for m in (cb, hb):
                jobs.append(J(f"D2_{m}_f{f}_{p}_s0", MODELS[m], p, 0, COST[m] * 4 / f * 2, factor=f))
            jobs.append(J(f"D2_{tb}_f{f}_{p}_s0", MODELS[tb], p, 0, COST[tb] * (4 / f) ** 2 * 2, factor=f))
    for f in (4, 8):
        for p in ("speed_mid", "sev_max_nmid"):
            for m in (cb, tb):
                jobs.append(J(f"D2_{m}_f{f}decim_{p}_s0", MODELS[m], p, 0, COST[m], factor=f, agg="decim"))
    return jobs


def final_models(sel):
    """name -> (spec, recipe, extra fields) with each family's S3 recipe."""
    rec = {t: recipe(r["lr"], r["wd"], r["epochs"]) for t, r in sel["final_recipe"].items()}
    b = sel["best"]
    out = {"T1": (MODELS["T1"], rec["T1"], {}), "Tbest": (MODELS[b["transformer"]], rec["Tbest"], {}),
           "Hbest": (MODELS[b["hybrid"]], rec["Hbest"], {}), "C1": (MODELS["C1"], rec["Cbest"], {}),
           "Cbest": (MODELS[b["cnn"]], rec["Cbest"], {}), "M1": (MODELS["M1"], rec["M1"], {}),
           "T5amp": (MODELS["T1"], rec["T1"], {"amp": 8, "gain_aug": 1}),
           "C1amp": (MODELS["C1"], rec["Cbest"], {"amp": 8, "gain_aug": 1})}
    return out


def s7(sel):
    jobs = []
    for name, (spec, r, extra) in final_models(sel).items():
        for p in ["random_p2"] + PRIMARY + ["bear35", "imb35"]:
            for s in (0, 1, 2):
                jobs.append(J(f"S7_{name}_{p}_s{s}", spec, p, s, 2.0, recipe=r,
                              robust=int(p in ("random_p2", "speed_mid")),
                              quant=[8, 10] if s == 0 and p in ("random_p2", "sev_max_nmid")
                              and name in ("T1", "Tbest", "Hbest", "Cbest") else None, **extra))
    return jobs


def s4(sel):
    rT = recipe(**{k: sel["final_recipe"]["T1"][k] for k in ("lr", "wd", "epochs")})
    rC = recipe(**{k: sel["final_recipe"]["Cbest"][k] for k in ("lr", "wd", "epochs")})
    jobs = []
    for p in ("random_p2", "speed_mid", "sev_max_nmid"):
        for s in (0, 1, 2):
            for a, spec in ABLATIONS.items():
                jobs.append(J(f"S4_{a}_{p}_s{s}", spec, p, s, 2.0, recipe=rT, robust=int(p == "random_p2")))
            for a, spec in (("C_att", "CNNATT:N1"), ("C_noatt", "CNNNOATT:N1")):
                jobs.append(J(f"S4_{a}_{p}_s{s}", spec, p, s, 1.0, recipe=rC, robust=int(p == "random_p2")))
    return jobs


def s6_s8(sel):
    fm = final_models(sel)
    jobs = []
    for name in ("T1", "Tbest", "Hbest", "Cbest", "T5amp"):
        spec, r, extra = fm[name]
        for p in ("random_p2", "sev_max_nmid"):
            for s in (0, 1, 2):
                jobs.append(J(f"S6_{name}_noiseaug_{p}_s{s}", spec, p, s, 2.5, recipe=r, noise_aug=1,
                              robust=int(p == "random_p2"), **extra))
    for name in ("T1", "Tbest", "Hbest", "Cbest", "M1"):
        spec, r, extra = fm[name]
        for frac in (0.05, 0.1, 0.25, 0.5):
            for s in (0, 1, 2):
                jobs.append(J(f"S8_{name}_frac{frac}_random_p2_ss{s}", spec, "random_p2", s, 2.0,
                              recipe=r, frac=frac, subset_seed=s, **extra))
    return jobs


def amp2x2():
    """Amplitude-aware CNN quick experiment (2x2: {Transformer, CNN} x {tokens, tokens + 8 ln sigma}),
    SP03 recipe R0, seed 42, no gain / noise augmentation. random_p2 T1 / C1 reuse the S1 B0
    checkpoints (evaluation only); every hold-out model is trained on its own split."""
    m = {"T1": MODELS["T1"], "T1amp": MODELS["T1"], "C1": MODELS["C1"], "C1amp": MODELS["C1"]}
    jobs = []
    for p in ("random_p2", "bear35", "imb35"):
        for name, spec in m.items():
            amp = {"amp": 8} if name.endswith("amp") else {}
            reuse = {"from_ckpt": f"S1_B0_{name}_R0_p2_s42"} if p == "random_p2" and not amp else {}
            c = (COST[name[:2]] * (0.3 if reuse else 2)) * (1 if p == "random_p2" else 1.3)
            jobs.append(J(f"AC_{name}_R0_{p}_s42", spec, p, 42, c, recipe="R0",
                          robust=int(p == "random_p2"), rank=int(p != "random_p2"), **amp, **reuse))
    return jobs


def amp2x2_seeds():
    """Confirmation of amp2x2 random_p2 with seeds 1 and 2 (all four models trained)."""
    m = {"T1": MODELS["T1"], "T1amp": MODELS["T1"], "C1": MODELS["C1"], "C1amp": MODELS["C1"]}
    return [J(f"AC_{name}_R0_random_p2_s{s}", spec, "random_p2", s, COST[name[:2]] * 2, recipe="R0",
              robust=1, **({"amp": 8} if name.endswith("amp") else {}))
            for s in (1, 2) for name, spec in m.items()]


def jobset(name):
    sel = json.loads(SEL.read_text()) if SEL.exists() else {}
    fn = {"s1": s1, "s2": s2, "s12": lambda: s1() + s2(), "s35": lambda: s3(sel) + s5_screen(sel),
          "amp2x2": amp2x2, "amp2x2s": amp2x2_seeds,
          "main": lambda: s4(sel) + s7(sel) + s6_s8(sel)}
    if name in fn:
        jobs = fn[name]()
    else:
        jobs = {"s3": s3, "s3long": s3_long, "s5": s5_screen, "s7": s7, "s4": s4, "s68": s6_s8}[name](sel)
    ids = [j["id"] for j in jobs]
    assert len(ids) == len(set(ids)), "duplicate job ids"
    if name == "main":           # seed-major order: a quota stop leaves every model equally covered
        st = {"S7": 0, "S4": 1, "S6": 2, "S8": 3}
        return sorted(jobs, key=lambda j: (j["seed"], st[j["id"].split("_")[0]], -j.get("cost", 1.0)))
    # within a round, earlier stages first (they unblock later choices), heavy jobs first inside
    order = {"S1": 0, "S2": 1, "S3": 2, "S3u": 3, "D1": 4, "D2": 5, "AC": 0}
    return sorted(jobs, key=lambda j: (order.get(j["id"].split("_")[0], 9), j.get("rank", 0),
                                       -j.get("cost", 1.0)))
