#!/usr/bin/env python3
"""Volume-shift robustness: change the total transfer volume while keeping the
request size, then ask whether the class is still recognised.

Training data is the 1x baseline session (batch2). Test sets are the 0.5x and 2x
sessions, collected on the same machine with the same code. If accuracy holds,
the sixteen-feature model is reading request structure rather than total size.
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL, VOL

Q = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(Q, "results", "canonical_volume_shift.json")
SEED = 0


def load(root, N=200):
    man = [json.loads(l) for l in open(os.path.join(root, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] == "baseline"]
    X = pd.DataFrame([feat(root, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return X, pd.Series([m["app"] for m in ok])



def _require(root, label):
    """Fail with a clear message when a dataset ships without its traces."""
    if not os.path.exists(os.path.join(root, "traces")):
        raise SystemExit(
            "%s: traces are not part of this package (only manifest.jsonl is "
            "shipped for this dataset). See README section 2." % label)

b1 = load(_require(os.path.join(Q, "data", "batch2"), "batch2"))
s05 = load(_require(os.path.join(Q, "data", "scale05"), "scale05"))
s20 = load(_require(os.path.join(Q, "data", "scale20"), "scale20"))
res = {}

# payload actually transferred, from the manifests
def payload(root):
    man = [json.loads(l) for l in open(os.path.join(root, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    df = pd.DataFrame([(m["app"], m["n_datagrams"], m["duration_s"]) for m in man if m.get("ok")],
                      columns=["app", "pkts", "dur"])
    return df.groupby("app")[["pkts", "dur"]].mean().round(1)

print("mean datagrams per flow (baseline):")
for name, root in (("1x", "batch2"), ("0.5x", "scale05"), ("2x", "scale20")):
    g = payload(os.path.join(Q, "data", root))
    print(f"  {name:5s} " + "  ".join(f"{a}:{int(r.pkts)}" for a, r in g.iterrows()))
    res.setdefault("datagrams", {})[name] = {a: int(r.pkts) for a, r in g.iterrows()}

m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(b1[0][ALL], b1[1])
mp = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(b1[0][VOL], b1[1])
from sklearn.model_selection import StratifiedKFold
def cvf1(X, y, cols, k=5):
    skf = StratifiedKFold(k, shuffle=True, random_state=SEED)
    sc = []
    for tr, te in skf.split(X[cols], y):
        mm = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X.iloc[tr][cols], y.iloc[tr])
        sc.append(f1_score(y.iloc[te], mm.predict(X.iloc[te][cols]), average="macro", zero_division=0))
    return float(np.mean(sc))

# 1x row is in-session cross-validation, not train=test
b1_full = cvf1(b1[0], b1[1], ALL); b1_probe = cvf1(b1[0], b1[1], VOL)
res.setdefault("transfer", {})["1x"] = {"full": round(b1_full, 3), "probe": round(b1_probe, 3)}
print(f"  1x in-session CV        : full {b1_full:.3f}  probe {b1_probe:.3f}")
for name, (X, y) in (("0.5x", s05), ("2x", s20)):
    f = f1_score(y, m.predict(X[ALL]), average="macro", zero_division=0)
    fp = f1_score(y, mp.predict(X[VOL]), average="macro", zero_division=0)
    res.setdefault("transfer", {})[name] = {"full": round(float(f), 3), "probe": round(float(fp), 3)}
    print(f"  train@1x -> test@{name:5s}: full {f:.3f}  probe {fp:.3f}")

json.dump(res, open(OUT, "w"), indent=2)
print("\nwrote", OUT)
