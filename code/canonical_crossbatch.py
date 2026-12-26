#!/usr/bin/env python3
"""Cross-session evaluation: train on one collection batch, test on another.

Batch 1 is the controlled family collected earlier (v1 subset); batch 2 was
collected in a separate session on the same testbed. Within-batch CV is the
optimistic number; cross-batch transfer is the number that answers "does this
survive a new collection session".
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL, VOL

WS = os.environ.get("QUIC_CT_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "canonical_crossbatch.json")
CONDS = ["baseline", "delay", "limited"]
SEED = 0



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


def load(root, version=None, N=200):
    man = [json.loads(l) for l in open(os.path.join(root, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in CONDS]
    if version:
        ok = [m for m in ok if str(m.get("version")) == str(version)]
    X = pd.DataFrame([feat(root, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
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


def cross(Xtr, ytr, Xte, yte, cols):
    m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(Xtr[cols], ytr)
    p = m.predict(Xte[cols])
    return float(f1_score(yte, p, average="macro", zero_division=0)), p


def boot(y, pred, groups, n=2000):
    rng = np.random.default_rng(SEED)
    uniq = sorted(set(groups))
    idx_by = {u: [i for i, x in enumerate(groups) if x == u] for u in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = [i for u in pick for i in idx_by[u]]
        yy = [y[i] for i in idx]
        if len(set(yy)) < 2:
            continue
        vals.append(f1_score(yy, [pred[i] for i in idx], average="macro", zero_division=0))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


res = {}
b1 = load(_corpus("data_equal"), version="1")

def _require(root, label):
    """Fail with a clear message when a dataset ships without its traces."""
    if not os.path.exists(os.path.join(root, "traces")):
        raise SystemExit(
            "%s: traces are not part of this package (only manifest.jsonl is "
            "shipped for this dataset). See README section 2." % label)

b2 = load(_require(_corpus("batch2"), "batch2"))
print(f"batch1 v1: {len(b1[1])} flows   batch2: {len(b2[1])} flows")

for name, (X, y, rep) in (("batch1", b1), ("batch2", b2)):
    f_full, s_full, _ = cv(X, y, ALL)
    f_probe, s_probe, _ = cv(X, y, VOL)
    res[name] = {"n": int(len(y)), "indist_full": round(f_full, 3), "indist_probe": round(f_probe, 3)}
    print(f"{name:7s} in-distribution  full {f_full:.3f}+-{s_full:.3f}  probe {f_probe:.3f}")

for a, b, tag in ((b1, b2, "batch1->batch2"), (b2, b1, "batch2->batch1")):
    Xa, ya, _ = a; Xb, yb, rb = b
    f_full, p_full = cross(Xa, ya, Xb, yb, ALL)
    f_probe, _ = cross(Xa, ya, Xb, yb, VOL)
    ci = boot(list(yb), list(p_full), rb)
    res[tag] = {"n_train": int(len(ya)), "n_test": int(len(yb)),
                "full": round(f_full, 3), "probe": round(f_probe, 3), "ci": ci}
    print(f"{tag}  full {f_full:.3f}  probe {f_probe:.3f}  CI {ci}")

json.dump(res, open(OUT, "w"), indent=2)
print("\nwrote", OUT)
