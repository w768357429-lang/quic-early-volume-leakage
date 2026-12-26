#!/usr/bin/env python3
"""Observation-budget fillability and leave-one-cell-out statistics:
  1. full vs probe at every fillable budget (controlled 10-500, leaked 10-20)
  2. paired out-of-fold difference (full - probe) at N=200 with a repeat-clustered CI
  3. leave-one-cell-out with a cell-clustered bootstrap CI
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL, VOL


WS = os.environ.get("QUIC_CT_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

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


OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "canonical_fillable.json")
CONDS = ["baseline", "delay", "limited"]
SEED = 0
BUDGETS = {"controlled": [10, 20, 50, 100, 200, 500], "leaked": [10, 20]}


def load(d, N):
    root = d
    man = [json.loads(l) for l in open(os.path.join(root, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in CONDS]
    X = pd.DataFrame([feat(root, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in ok])
    c = pd.Series([m["condition"] for m in ok])
    rep = np.array([m.get("repeat", 0) for m in ok])
    return X, y, c, rep


def cv_oof(X, y, cols, k=5):
    skf = StratifiedKFold(k, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y), dtype=object)
    sc = []
    for tr, te in skf.split(X[cols], y):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X.iloc[tr][cols], y.iloc[tr])
        p = m.predict(X.iloc[te][cols])
        oof[te] = p
        sc.append(f1_score(y.iloc[te], p, average="macro", zero_division=0))
    return float(np.mean(sc)), oof


def boot_ci(sample_fn, units, n=2000):
    rng = np.random.default_rng(SEED)
    uniq = sorted(set(units))
    idx_by = {u: [i for i, x in enumerate(units) if x == u] for u in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = [i for u in pick for i in idx_by[u]]
        vals.append(sample_fn(idx))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


res = {"probe_table": {}, "paired": {}, "loco_cell_ci": {}}

print("== fillable budgets: full vs probe ==")
for name, d in (("controlled", _corpus("data_equal")), ("leaked", _corpus("data"))):
    rows = []
    for N in BUDGETS[name]:
        X, y, c, rep = load(d, N)
        f_full, _ = cv_oof(X, y, ALL)
        f_probe, _ = cv_oof(X, y, VOL)
        rows.append({"N": N, "n": int(len(y)), "full": round(f_full, 3),
                     "probe": round(f_probe, 3), "gap": round(f_full - f_probe, 3)})
        print(f"  {name:11s} N={N:<4d} n={len(y):3d} full {f_full:.3f}  probe {f_probe:.3f}")
    res["probe_table"][name] = rows

print("\n== paired out-of-fold difference at N=200 (repeat-clustered) ==")
X, y, c, rep = load(_corpus("data_equal"), 200)
f_full, oof_full = cv_oof(X, y, ALL)
f_probe, oof_probe = cv_oof(X, y, VOL)
yy = list(y)


def diff_f1(idx):
    yt = [yy[i] for i in idx]
    if len(set(yt)) < 2:
        return np.nan
    a = f1_score(yt, [oof_full[i] for i in idx], average="macro", zero_division=0)
    b = f1_score(yt, [oof_probe[i] for i in idx], average="macro", zero_division=0)
    return a - b


ci = boot_ci(diff_f1, rep)
res["paired"] = {"full": round(f_full, 3), "probe": round(f_probe, 3),
                 "diff": round(f_full - f_probe, 4), "ci": ci}
print(f"  full {f_full:.3f}  probe {f_probe:.3f}  diff {f_full-f_probe:+.4f}  CI {ci}")

print("\n== leave-one-cell-out with cell-clustered bootstrap ==")
cells = [(a, cd) for a in sorted(y.unique()) for cd in sorted(c.unique())]
yt, yp, cell_of = [], [], []
for app, cd in cells:
    mtr = ~((y == app) & (c == cd)); mte = (y == app) & (c == cd)
    if not mte.any():
        continue
    m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X[mtr][ALL], y[mtr])
    pred = m.predict(X[mte][ALL])
    yt += list(y[mte]); yp += list(pred); cell_of += [f"{app}|{cd}"] * int(mte.sum())
pooled = f1_score(yt, yp, average="macro", zero_division=0)


def loco_f1(idx):
    yy2 = [yt[i] for i in idx]
    if len(set(yy2)) < 2:
        return np.nan
    return f1_score(yy2, [yp[i] for i in idx], average="macro", zero_division=0)


ci_cell = boot_ci(loco_f1, cell_of)
res["loco_cell_ci"] = {"pooled": round(float(pooled), 3), "ci": ci_cell, "n_cells": len(cells)}
print(f"  pooled {pooled:.3f}  cell-clustered CI {ci_cell}")

json.dump(res, open(OUT, "w"), indent=2)
print("\nwrote", OUT)
