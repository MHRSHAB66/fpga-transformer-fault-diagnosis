"""SP03 FINAL held-out test evaluation -- PREPARED, NOT EXECUTED.

This is the only SP03 code path that reads the original test split (391 files). It runs
only when the frozen protocol file exists AND the caller passes its SHA-256 with
--approve, i.e. after the project owner has approved the frozen protocol. Nothing in
the protocol may be changed after approval; any change changes the hash.

Protocol (artifacts/research/SP03_20261218/final_test_protocol.json) freezes:
  * neural models: checkpoint path + SHA-256 (+ amplitude standardizer)
  * classical models: classifier, features, seed and training set (refit deterministically;
    the refit must reproduce the recorded validation predictions exactly, else abort)
  * metrics, bootstrap settings and comparison pairs.

Intended execution (Kaggle, after approval):
    python -m tools.research.sp03_final_test --raw-dir <MAFAULDA> --cache <sp03_cache> \
        --protocol final_test_protocol.json --approve <sha256> --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--approve", required=True, help="SHA-256 of the approved protocol file")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    proto_path = Path(args.protocol)
    if not proto_path.exists():
        sys.exit("frozen protocol not found; the final test is not authorized")
    if sha256(proto_path) != args.approve:
        sys.exit("protocol hash does not match the approved hash; refusing to touch the test split")
    proto = json.loads(proto_path.read_text())
    if proto.get("status") != "frozen":
        sys.exit("protocol status is not 'frozen'")
    for m in proto["neural"]:
        if sha256(m["checkpoint"]) != m["checkpoint_sha256"]:
            sys.exit(f"checkpoint changed after freezing: {m['checkpoint']}")

    import torch
    from tools.research.sp02_amplitude import split_index, window_arrays
    from tools.research.sp03_benchmark import (AMP_EPS, AMP_FAMILIES, Cache, _clf, _feat,
                                               amp_input, build_model, cm_of, metrics_from_cm,
                                               spec_features)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    _, _, te = split_index(args.raw_dir)
    X, S, SP, Y, F = [], [], [], [], []
    from src.config import LABEL_MAP
    for i, (p, l) in enumerate(zip(te["filepath"], te["label"])):
        _, sig, tok = window_arrays(str(p))
        X.append(tok)
        S.append(sig)
        SP.append(spec_features(tok))
        Y.append(np.full(len(tok), LABEL_MAP[l]))
        F.append(np.full(len(tok), i))
    X, S, SP = np.concatenate(X), np.concatenate(S), np.concatenate(SP)
    Y, F = np.concatenate(Y), np.concatenate(F)
    logsig = np.log(S.astype(np.float64) + AMP_EPS)
    results, preds = {"protocol_sha256": args.approve, "test_files": len(te),
                      "test_windows": int(len(Y))}, {}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for m in proto["neural"]:
        ck = torch.load(m["checkpoint"], map_location="cpu", weights_only=False)
        model = build_model(m["family"]).to(dev).eval()
        model.load_state_dict(ck["model_state_dict"])
        st = [torch.tensor(np.asarray(v), dtype=torch.float32, device=dev)
              for v in (ck.get("amp_stats") or m.get("amp_stats") or [])]
        lg = []
        with torch.no_grad():
            for i in range(0, len(X), 2048):
                xb = torch.as_tensor(X[i:i + 2048], device=dev)
                if m["family"] in AMP_FAMILIES:
                    ls = torch.as_tensor(logsig[i:i + 2048].astype(np.float32), device=dev)
                    lg.append(model(xb, amp_input(m["family"], ls, st, torch)).cpu().numpy())
                else:
                    lg.append(model(xb).cpu().numpy())
        p = np.concatenate(lg).argmax(1)
        preds[m["name"]] = p.astype(np.int8)
        results[m["name"]] = metrics_from_cm(cm_of(p, Y))
    C = Cache(args.cache)
    spec_pool = np.concatenate([C.load("spec_train", False), C.load("spec_val", False)])
    sig_pool = np.concatenate([C.load("sig_train", False), C.load("sig_val", False)])
    ls_pool = np.log(sig_pool.astype(np.float64) + AMP_EPS)
    for m in proto["classical"]:
        tr_f, sel_f, _ = C.split_files("random")
        rtr, rsel = C.rows_of_files(tr_f), C.rows_of_files(sel_f)
        clf = _clf(m["clf"], m["seed"])
        clf.fit(_feat(m["feat"], spec_pool[rtr], ls_pool[rtr]), C.y_pool[rtr])
        val_pred = clf.predict(_feat(m["feat"], spec_pool[rsel], ls_pool[rsel]))
        recorded = np.load(m["recorded_preds"])["sel_pred"]
        if not np.array_equal(val_pred.astype(np.int8), recorded):
            sys.exit(f"refit of {m['name']} does not reproduce its recorded validation "
                     "predictions; aborting before the test split is scored")
        p = clf.predict(_feat(m["feat"], SP, logsig))
        preds[m["name"]] = p.astype(np.int8)
        results[m["name"]] = metrics_from_cm(cm_of(p, Y))
    (out / "final_test_results.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(out / "final_test_preds.npz", y=Y, fid=F, **preds)


if __name__ == "__main__":
    main()
