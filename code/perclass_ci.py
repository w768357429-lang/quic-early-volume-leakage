#!/usr/bin/env python3
"""Per-class precision/recall/F1 at N = 200 (controlled family) with bootstrap 95% CIs.

Uses out-of-fold predictions from 5-fold stratified CV (random forest, 300 trees,
seed 0) and resamples flows with replacement (B = 2000, default_rng(0)).

Usage:
    python code/perclass_ci.py [corpus_dir] [--out results/perclass_ci.json]

`corpus_dir` is the directory containing `manifest.jsonl` and `traces/`
(defaults to data/controlled). Point estimates and CI bounds are written to the
JSON file with full precision; stdout prints the 3-decimal summary.
"""
import argparse
import json
import os
import statistics
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = 1798521807
N = 200
B = 2000


def stats(v):
    if not v:
        return [0.0, 0.0, 0.0]
    return [round(statistics.mean(v), 3),
            round(statistics.stdev(v), 3) if len(v) > 1 else 0.0,
            round(statistics.median(v), 3)]


def iat(ts):
    if len(ts) < 2:
        return [0.0, 0.0]
    d = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    return [round(statistics.mean(d), 5),
            round(statistics.stdev(d), 5) if len(d) > 1 else 0.0]


def feat(ddir, flow_id, n):
    rows = [json.loads(l) for l in open(os.path.join(ddir, "traces", flow_id + ".jsonl"),
                                        encoding="utf-8") if l.strip()]
    up = [r for r in rows if r["dir"] == "up"][:n]
    dn = [r for r in rows if r["dir"] == "dn"][:n]
    hs = [r for r in rows if r.get("long")]
    f = {}
    f["version_hdr"] = 2 if any(r.get("version") == V2 for r in hs) else (1 if any("version" in r for r in hs) else 0)
    f["dcid_len"] = statistics.mode([r["dcid_len"] for r in hs if "dcid_len" in r]) if [r for r in hs if "dcid_len" in r] else 0
    f["scid_len"] = statistics.mode([r["scid_len"] for r in hs if "scid_len" in r]) if [r for r in hs if "scid_len" in r] else 0
    f["hs_n_pkts"] = len(hs)
    f["hs_bytes_up"] = sum(r["size"] for r in hs if r["dir"] == "up")
    f["hs_bytes_dn"] = sum(r["size"] for r in hs if r["dir"] == "dn")
    for k, v in zip(["up_sm", "up_ss", "up_smed"], stats([r["size"] for r in up])):
        f[k] = v
    for k, v in zip(["dn_sm", "dn_ss", "dn_smed"], stats([r["size"] for r in dn])):
        f[k] = v
    for k, v in zip(["up_im", "up_is"], iat([r["t"] for r in up])):
        f[k] = v
    for k, v in zip(["dn_im", "dn_is"], iat([r["t"] for r in dn])):
        f[k] = v
    return f


def main():
    ap = argparse.ArgumentParser(description="Per-class P/R/F1 with flow bootstrap CIs (PDF Table 4)")
    ap.add_argument("corpus", nargs="?", default=os.path.join(REPO, "data", "controlled"),
                    help="Directory containing manifest.jsonl and traces/ (default: data/controlled)")
    ap.add_argument("--out", default=None,
                    help="Output JSON path (default: <repo>/results/perclass_ci.json)")
    args = ap.parse_args()
    ddir = os.path.abspath(args.corpus)
    out_path = os.path.abspath(args.out) if args.out else os.path.join(REPO, "results", "perclass_ci.json")

    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok")]
    y = np.array([m["app"] for m in ok])
    X = pd.DataFrame([feat(ddir, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    classes = sorted(set(y))
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    oof = np.empty(len(y), dtype=object)
    for tr, te in skf.split(X, y):
        m = RandomForestClassifier(n_estimators=300, random_state=0)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])

    print(f"flows={len(y)} classes={classes}")
    rng = np.random.default_rng(0)
    res = {"n": int(len(y)), "N": N, "B": B, "classes": [str(c) for c in classes], "per_class": {}}
    for ci, c in enumerate(classes):
        p, r, f1, _ = precision_recall_fscore_support(y == c, oof == c, average="binary", zero_division=0)
        bp, br, bf = [], [], []
        n = len(y)
        for _ in range(B):
            idx = rng.integers(0, n, n)
            yy = (y[idx] == c)
            pp = (oof[idx] == c)
            if yy.sum() == 0:
                continue
            pv, rv, fv, _ = precision_recall_fscore_support(yy, pp, average="binary", zero_division=0)
            bp.append(pv)
            br.append(rv)
            bf.append(fv)
        ci_p = [float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))]
        ci_r = [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))]
        ci_f = [float(np.percentile(bf, 2.5)), float(np.percentile(bf, 97.5))]
        print(f"{str(c):12s} P={p:.3f} [{ci_p[0]:.3f},{ci_p[1]:.3f}]  "
              f"R={r:.3f} [{ci_r[0]:.3f},{ci_r[1]:.3f}]  "
              f"F1={f1:.3f} [{ci_f[0]:.3f},{ci_f[1]:.3f}]")
        res["per_class"][str(c)] = {
            "P": float(p), "P_ci": ci_p,
            "R": float(r), "R_ci": ci_r,
            "F1": float(f1), "F1_ci": ci_f,
        }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("\nwrote", out_path)


if __name__ == "__main__":
    sys.exit(main())
