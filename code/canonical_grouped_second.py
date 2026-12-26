import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import f1_score
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL

WS = os.environ.get("QUIC_CT_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
D4 = os.environ.get("QUIC_CT_SECOND_IMPL",
                   os.path.join(WS, "data", "second_impl"))
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "canonical_grouped_second.json")
SEED = 0

man = [json.loads(l) for l in open(os.path.join(D4, "manifest.jsonl"), encoding="utf-8") if l.strip()]
ok = [m for m in man if m.get("rc", 0) == 0]


def rep_of(m):
    t = re.search(r"_(\d+)$", m["flow_id"])
    return int(t.group(1)) if t else 0


res = {}
for prof in ("original", "equal"):
    sub = [m for m in ok if m.get("profile") == prof]
    X = pd.DataFrame([feat(D4, m["flow_id"], 10) for m in sub]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in sub])
    g = np.array([rep_of(m) for m in sub])

    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    a = []
    for tr, te in skf.split(X, y):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X.iloc[tr][ALL], y.iloc[tr])
        a.append(f1_score(y.iloc[te], m.predict(X.iloc[te][ALL]), average="macro", zero_division=0))
    gkf = GroupKFold(n_splits=5)
    b = []
    for tr, te in gkf.split(X, y, g):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X.iloc[tr][ALL], y.iloc[tr])
        b.append(f1_score(y.iloc[te], m.predict(X.iloc[te][ALL]), average="macro", zero_division=0))
    res[prof] = {"n": len(sub), "n_groups": int(len(set(g))),
                 "instance_cv": round(float(np.mean(a)), 3), "instance_std": round(float(np.std(a)), 3),
                 "repeat_grouped_cv": round(float(np.mean(b)), 3), "repeat_grouped_std": round(float(np.std(b)), 3)}
    print(f"quic-go {prof:9s} n={len(sub):3d} groups={len(set(g)):2d}  "
          f"instance {np.mean(a):.3f}±{np.std(a):.3f}  grouped {np.mean(b):.3f}±{np.std(b):.3f}")

json.dump(res, open(OUT, "w"), indent=2)
print("wrote", OUT)
