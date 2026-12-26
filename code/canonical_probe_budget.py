#!/usr/bin/env python3
"""Volume probe across the whole observation-budget range.

For each N, reports full 16-feature macro-F1 and the four-feature volume probe,
on both families, with the gap between them. This answers whether the signal at
large N is still reproducible from window volume alone.
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL, VOL  # noqa: E402

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(WS, "results", "canonical_probe_budget.json")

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
    rep = np.array([m.get("repeat", 0) for m in ok])
    return X, y, rep


def cv(X, y, cols, k=5):
    skf = StratifiedKFold(k, shuffle=True, random_state=SEED)
    sc, oof = [], np.zeros(len(y), dtype=object)
    for tr, te in skf.split(X[cols], y):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X.iloc[tr][cols], y.iloc[tr])
        p = m.predict(X.iloc[te][cols])
        oof[te] = p
        sc.append(f1_score(y.iloc[te], p, average="macro", zero_division=0))
    return float(np.mean(sc)), float(np.std(sc)), oof


def boot(y, pred, groups, n=1000, seed=0):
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
    for name, d in (("leaked", _corpus("data")),
                    ("controlled", _corpus("data_equal"))):
        rows = []
        for N in BUDGETS:
            X, y, rep = load(d, N)
            f_full, s_full, oof = cv(X, y, ALL)
            f_vol, s_vol, _ = cv(X, y, VOL)
            rows.append({"N": N, "n": int(len(y)),
                         "full": round(f_full, 3), "full_std": round(s_full, 3),
                         "probe": round(f_vol, 3), "probe_std": round(s_vol, 3),
                         "gap": round(f_full - f_vol, 3)})
            print(f"{name:11s} N={N:<5d} full {f_full:.3f}  probe {f_vol:.3f}  gap {f_full - f_vol:+.3f}")
        res[name] = rows
    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
