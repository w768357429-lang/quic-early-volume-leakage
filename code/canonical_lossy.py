import json, os, sys
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, r"C:\Users\76835\Documents\deepseek-harness\default-workspace\quic-ct")
from canonical_pipeline import feat, ALL

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
d = os.path.join(WS, "data")
man = [json.loads(l) for l in open(os.path.join(d, "manifest.jsonl"), encoding="utf-8") if l.strip()]
ok = [m for m in man if m.get("ok")]
X = pd.DataFrame([feat(d, m["flow_id"], 200) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
y = pd.Series([m["app"] for m in ok]); cond = pd.Series([m["condition"] for m in ok]); ver = pd.Series([str(m.get("version")) for m in ok])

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
    print(label, out)
