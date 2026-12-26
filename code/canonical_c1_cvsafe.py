#!/usr/bin/env python3
"""CV-safe version of the volume-correlation feature ranking.

The published ranking was computed on the whole leaked family and then used
inside 5-fold CV, so the test folds informed which features were kept. Here the
Spearman ranking is recomputed **inside each training fold** and the top-k /
bottom-k features are selected from the training rows only.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL, VOL  # noqa: E402

WS = os.environ.get(
    "QUIC_CT_WS",
    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")),
)

def _corpus(name):
    """Resolve a corpus family to the directory holding manifest.jsonl."""
    alias = {"data_equal": "controlled", "data": "leaked"}
    candidates = [os.path.join(WS, name), os.path.join(WS, "data", name)]
    if name in alias:
        candidates.append(os.path.join(WS, "data", alias[name]))
        candidates.append(os.path.join(WS, alias[name]))
    for c in candidates:
        if os.path.exists(os.path.join(c, "manifest.jsonl")):
            return c
    return candidates[0]


OUT = os.path.join(WS, "results", "canonical_c1_cvsafe.json")
SEED = 0
CONDS = ["baseline", "delay", "limited"]
K = 4


def load(ddir, N):
    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in CONDS]
    X = pd.DataFrame([feat(ddir, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in ok])
    return X, y


def rank_features(Xtr):
    """Spearman |rho| against log early volume, computed on training rows only."""
    z = np.log1p(Xtr["bytes_up"].values + Xtr["bytes_dn"].values)
    cors = {}
    for c in ALL:
        v = Xtr[c].values.astype(float)
        cors[c] = 0.0 if np.std(v) == 0 else float(spearmanr(v, z).statistic)
    return sorted(cors.items(), key=lambda kv: -abs(kv[1]))


def main():
    res = {}
    for name, d in (("leaked", _corpus("data")), ("controlled", _corpus("data_equal"))):
        X, y = load(os.path.join(WS, d), 10)
        skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
        scores = {"all": [], "top4": [], "bot4": []}
        picks = []
        for tr, te in skf.split(X, y):
            Xtr, ytr = X.iloc[tr], y.iloc[tr]
            ranked = rank_features(Xtr)
            top = [c for c, _ in ranked[:K]]
            bot = [c for c, _ in ranked[-K:]]
            picks.append({"top": top, "bot": bot})
            for tag, cols in (("all", ALL), ("top4", top), ("bot4", bot)):
                m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(Xtr[cols], ytr)
                scores[tag].append(f1_score(y.iloc[te], m.predict(X.iloc[te][cols]),
                                            average="macro", zero_division=0))
        res[name] = {k: round(float(np.mean(v)), 3) for k, v in scores.items()}
        res[name]["std"] = {k: round(float(np.std(v)), 3) for k, v in scores.items()}
        res[name]["n"] = int(len(y))
        print(f"{name:11s} n={len(y):3d}  all {np.mean(scores['all']):.3f}  "
              f"top4 {np.mean(scores['top4']):.3f}  bot4 {np.mean(scores['bot4']):.3f}")
        # stability of the selection
        topsets = {tuple(sorted(p["top"])) for p in picks}
        print(f"            distinct top-4 sets across folds: {len(topsets)}")
    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)
    print("\nNOTE: the previously published numbers were computed with a ranking")
    print("      fitted on all flows (selection leakage). Use these instead.")


if __name__ == "__main__":
    main()
