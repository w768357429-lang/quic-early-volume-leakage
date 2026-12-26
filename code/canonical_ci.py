#!/usr/bin/env python3
"""Repeat-clustered bootstrap 95% CIs on the v1-only controlled subset.

Writes canonical_ci.json with in-distribution (`indist`), leave-one-cell-out
(`loco`) and baseline -> delay (`delay`) results. The resampling unit is the
collection repeat, not the individual flow, because flows sharing a repeat are
near-duplicates. PDF Table 12 reports `indist` from this file for the v1-only
in-distribution row and uses cell-clustered intervals for leave-one-cell-out.
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL  # noqa: E402

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(WS, "results", "canonical_ci.json")
SEED = 0
CONDS = ["baseline", "delay", "limited"]



def _corpus(name):
    """Resolve a corpus family to the directory holding manifest.jsonl.

    Accepts the author's layout (<WS>/<name>) and the shipped layout
    (<WS>/data/<name>), plus the family aliases used in this package.
    """
    alias = {"data_equal": "controlled", "data": "leaked"}
    candidates = [
        os.path.join(WS, name),
        os.path.join(WS, "data", name),
    ]
    if name in alias:
        candidates.append(os.path.join(WS, "data", alias[name]))
        candidates.append(os.path.join(WS, alias[name]))
    for c in candidates:
        if os.path.exists(os.path.join(c, "manifest.jsonl")):
            return c
    return candidates[0]


def load(ddir, N, conditions):
    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in conditions]
    X = pd.DataFrame([feat(ddir, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in ok])
    c = pd.Series([m["condition"] for m in ok])
    rep = np.array([m.get("repeat", 0) for m in ok])
    ver = pd.Series([str(m.get("version", "1")) for m in ok])
    return X, y, c, rep, ver


def boot(y, pred, groups, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    idx_by = {g: [i for i, x in enumerate(groups) if x == g] for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = [i for g in pick for i in idx_by[g]]
        yy = [y[i] for i in idx]
        if len(set(yy)) < 2:
            continue
        vals.append(f1_score(yy, [pred[i] for i in idx], average="macro", zero_division=0))
    return (round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3))


def main():
    res = {}
    X, y, c, rep, ver = load(_corpus("data_equal"), 200, CONDS)
    m1 = ver == "1"
    X1 = X[m1].reset_index(drop=True); y1 = y[m1].reset_index(drop=True)
    c1 = c[m1].reset_index(drop=True); r1 = rep[m1.values]

    # in-distribution
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y1), dtype=object)
    for tr, te in skf.split(X1, y1):
        oof[te] = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(
            X1.iloc[tr][ALL], y1.iloc[tr]).predict(X1.iloc[te][ALL])
    f1i = f1_score(y1, oof, average="macro", zero_division=0)
    res["indist"] = {"f1": round(float(f1i), 3), "ci": boot(list(y1), list(oof), r1)}
    print("in-distribution", res["indist"])

    # leave one cell out
    yt, yp, gp = [], [], []
    for app in sorted(y1.unique()):
        for cd in sorted(c1.unique()):
            mtr = ~((y1 == app) & (c1 == cd)); mte = (y1 == app) & (c1 == cd)
            if not mte.any():
                continue
            mm = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X1[mtr][ALL], y1[mtr])
            yt += list(y1[mte]); yp += list(mm.predict(X1[mte][ALL])); gp += list(r1[np.array(mte)])
    res["loco"] = {"f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 3),
                   "ci": boot(yt, yp, gp)}
    print("leave-one-cell-out", res["loco"])

    # baseline -> delay
    tr = c1 == "baseline"; te = c1 == "delay"
    mm = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X1[tr][ALL], y1[tr])
    p = mm.predict(X1[te][ALL])
    res["delay"] = {"f1": round(float(f1_score(y1[te], p, average="macro", zero_division=0)), 3),
                    "ci": boot(list(y1[te]), list(p), r1[np.array(te)])}
    print("baseline->delay", res["delay"])

    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
