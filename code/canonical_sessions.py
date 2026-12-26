#!/usr/bin/env python3
"""Same-environment session transfer: batch2 vs batch3, both collected on the VM.

batch1 (the controlled family in data_equal) was collected on a different host,
so batch2->batch1 is a cross-environment number, not a session number. batch2 and
batch3 were collected minutes apart on the same machine, same code, same profile,
so their cross-transfer estimates generalisation to an independent
collection session.
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL, VOL, SZ, TM, HS

Q = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(Q, "results", "canonical_sessions.json")
SEED = 0
CONDS = ["baseline", "delay", "limited"]


def load(root, N=200):
    man = [json.loads(l) for l in open(os.path.join(root, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in CONDS]
    X = pd.DataFrame([feat(root, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return X, pd.Series([m["app"] for m in ok]), np.array([m.get("repeat", 0) for m in ok])


def cv(X, y, cols, k=5):
    skf = StratifiedKFold(k, shuffle=True, random_state=SEED)
    sc = []
    for tr, te in skf.split(X[cols], y):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X.iloc[tr][cols], y.iloc[tr])
        sc.append(f1_score(y.iloc[te], m.predict(X.iloc[te][cols]), average="macro", zero_division=0))
    return float(np.mean(sc)), float(np.std(sc))


def cross(Xa, ya, Xb, yb, cols):
    m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(Xa[cols], ya)
    return float(f1_score(yb, m.predict(Xb[cols]), average="macro", zero_division=0))



def _require(root, label):
    """Fail with a clear message when a dataset ships without its traces."""
    if not os.path.exists(os.path.join(root, "traces")):
        raise SystemExit(
            "%s: traces are not part of this package (only manifest.jsonl is "
            "shipped for this dataset). See README section 2." % label)

b2 = load(_require(os.path.join(Q, "data", "batch2"), "batch2"))
b3 = load(_require(os.path.join(Q, "data", "batch3"), "batch3"))
res = {}

print(f"batch2 {len(b2[1])} flows   batch3 {len(b3[1])} flows")
for name, (X, y, _) in (("batch2", b2), ("batch3", b3)):
    f, s = cv(X, y, ALL)
    fp, _ = cv(X, y, VOL)
    res[name] = {"indist_full": round(f, 3), "indist_full_std": round(s, 3), "indist_probe": round(fp, 3)}
    print(f"  {name} in-distribution full {f:.3f}+-{s:.3f}  probe {fp:.3f}")

for a, b in ((("batch2", b2), ("batch3", b3)), (("batch3", b3), ("batch2", b2))):
    na, (Xa, ya, _) = a
    nb, (Xb, yb, _) = b
    f = cross(Xa, ya, Xb, yb, ALL)
    fp = cross(Xa, ya, Xb, yb, VOL)
    res[f"{na}->{nb}"] = {"full": round(f, 3), "probe": round(fp, 3)}
    print(f"  {na}->{nb}: full {f:.3f}  probe {fp:.3f}")

# what moved between the two sessions
print("\n  session-to-session feature shift (baseline, all classes):")
m1 = b2[0][b2[0].index.isin(b2[0].index)]  # noqa: F841
A = b2[0]; B = b3[0]
for fam, cols in (("handshake", HS), ("size", SZ), ("timing", TM)):
    vals = []
    for c in cols:
        sd = A[c].std() if A[c].std() > 1e-12 else 1e-12
        vals.append(abs((B[c].mean() - A[c].mean()) / sd))
    print(f"    {fam:10s} mean |shift| {np.mean(vals):5.2f} sd   max {np.max(vals):5.2f} sd")
    res.setdefault("shift", {})[fam] = {"mean": round(float(np.mean(vals)), 2), "max": round(float(np.max(vals)), 2)}

json.dump(res, open(OUT, "w"), indent=2)
print("\nwrote", OUT)
