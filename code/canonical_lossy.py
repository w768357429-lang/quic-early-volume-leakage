#!/usr/bin/env python3
"""Transfer from baseline to delay, limited and lossy (2% loss) conditions.

Writes canonical_lossy.json and prints per-setting macro-F1. The `v1 only` ->
`lossy` value (0.617) is the 2% loss transfer figure cited in Section 6.6 of the
manuscript alongside Table 12.
"""
import argparse
import json
import os
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL  # noqa: E402

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))


def _corpus(name):
    """Resolve a corpus family to a directory that holds manifest.jsonl.

    Accepts either layout:  <WS>/<name>/manifest.jsonl
    or                      <WS>/data/<name>/manifest.jsonl (shipped layout)
    """
    candidates = [os.path.join(WS, name), os.path.join(WS, "data", name)]
    alias = {"data_equal": "controlled", "data": "leaked"}
    if name in alias:
        candidates.append(os.path.join(WS, "data", alias[name]))
        candidates.append(os.path.join(WS, alias[name]))
    for c in candidates:
        if os.path.exists(os.path.join(c, "manifest.jsonl")):
            return c
    return candidates[0]


def main():
    ap = argparse.ArgumentParser(description="Baseline -> {delay, limited, lossy} transfer at N = 200")
    ap.add_argument("--out", default=os.path.join(WS, "results", "canonical_lossy.json"),
                    help="Output JSON path (default: <WS>/results/canonical_lossy.json)")
    args = ap.parse_args()

    d = _corpus("data")
    man = [json.loads(l) for l in open(os.path.join(d, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok")]
    X = pd.DataFrame([feat(d, m["flow_id"], 200) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in ok])
    cond = pd.Series([m["condition"] for m in ok])
    ver = pd.Series([str(m.get("version")) for m in ok])

    res = {}
    for label, mask_v in (("all versions", pd.Series([True] * len(y))), ("v1 only", ver == "1")):
        tr = (cond == "baseline") & mask_v
        out = {}
        for tgt in ("delay", "limited", "lossy"):
            te = (cond == tgt) & mask_v
            if not te.any():
                continue
            m = RandomForestClassifier(n_estimators=300, random_state=0).fit(X[tr][ALL], y[tr])
            p = m.predict(X[te][ALL])
            out[tgt] = round(float(f1_score(y[te], p, average="macro", zero_division=0)), 3)
        res[label] = out
        print(label, out)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()
