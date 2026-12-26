#!/usr/bin/env python3
"""Canonical observation-budget sweep.

Recomputes the data behind Figure 3 with the single canonical feature
implementation, for every N in 10..1000, on the three-condition subsets.
Writes `canonical_window.json`.
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL, HS, SZ, TM, VOL  # noqa: E402

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(WS, "results", "canonical_window.json")

def _corpus(name):
    """Resolve a corpus family to a directory that holds manifest.jsonl.

    Accepts either layout:  <WS>/<name>/manifest.jsonl   (author's layout)
    or                      <WS>/data/<name>/manifest.jsonl (shipped layout)
    """
    candidates = [
        os.path.join(WS, name),
        os.path.join(WS, "data", name),
    ]
    alias = {"data_equal": "controlled", "data": "leaked"}
    if name in alias:
        candidates.append(os.path.join(WS, "data", alias[name]))
        candidates.append(os.path.join(WS, alias[name]))
    for c in candidates:
        if os.path.exists(os.path.join(c, "manifest.jsonl")):
            return c
    return candidates[0]


SEED = 0
CONDS = ["baseline", "delay", "limited"]
BUDGETS = [10, 20, 50, 100, 200, 500, 1000]


def load(ddir, N):
    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in CONDS]
    X = pd.DataFrame([feat(ddir, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in ok])
    return X, y


def cv(X, y, cols, k=5):
    skf = StratifiedKFold(k, shuffle=True, random_state=SEED)
    s = []
    for tr, te in skf.split(X, y):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X.iloc[tr][cols], y.iloc[tr])
        s.append(f1_score(y.iloc[te], m.predict(X.iloc[te][cols]), average="macro", zero_division=0))
    return float(np.mean(s)), float(np.std(s))


def main():
    res = {}
    for name, d in (("leaked", _corpus("data")),
                    ("controlled", _corpus("data_equal"))):
        mean, std, n = [], [], None
        for N in BUDGETS:
            X, y = load(d, N)
            n = len(y)
            a, s = cv(X, y, ALL)
            mean.append(round(a, 3)); std.append(round(s, 3))
            print(f"{name:11s} N={N:<5d} n={len(y):3d}  macro-F1 {a:.3f} +- {s:.3f}")
        res[name] = {"N": BUDGETS, "mean": mean, "std": std, "n": n}
    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)
    print("\nfigure 3 currently hard-codes:")
    print("  leaked     ", [0.752, 0.718, 0.717, 0.694, 0.936, 0.979, 1.000])
    print("  controlled ", [0.263, 0.500, 0.480, 0.697, 0.954, 0.955, 0.956])


if __name__ == "__main__":
    main()
