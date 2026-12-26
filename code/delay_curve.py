#!/usr/bin/env python3
"""Latency sweep with bootstrap 95% CI: RF trained on baseline, tested at each
delay value -> delay-vs-F1 curve + error bars."""
import json, os, statistics
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

V2 = 1798521807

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


N = 200
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
WS = REPO
CORPUS = os.environ.get("QUIC_CT_WS")   # optional: author's corpus root
if CORPUS:
    WS = CORPUS
EQ = _corpus("data_equal")
SW = _corpus("delay_sweep")

def stats(v):
    if not v: return [0.0,0.0,0.0]
    return [round(statistics.mean(v),3), round(statistics.stdev(v),3) if len(v)>1 else 0.0, round(statistics.median(v),3)]
def iat(ts):
    if len(ts)<2: return [0.0,0.0]
    d=[ts[i+1]-ts[i] for i in range(len(ts)-1)]
    return [round(statistics.mean(d),5), round(statistics.stdev(d),5) if len(d)>1 else 0.0]
def feat(ddir, fid):
    rows=[json.loads(l) for l in open(os.path.join(ddir,"traces",fid+".jsonl"),encoding="utf-8") if l.strip()]
    up=[r for r in rows if r["dir"]=="up"][:N]; dn=[r for r in rows if r["dir"]=="dn"][:N]
    hs=[r for r in rows if r.get("long")]
    f={}
    f["version_hdr"]=2 if any(r.get("version")==V2 for r in hs) else (1 if any("version" in r for r in hs) else 0)
    f["dcid_len"]=statistics.mode([r["dcid_len"] for r in hs if "dcid_len" in r]) if [r for r in hs if "dcid_len" in r] else 0
    f["scid_len"]=statistics.mode([r["scid_len"] for r in hs if "scid_len" in r]) if [r for r in hs if "scid_len" in r] else 0
    f["hs_n_pkts"]=len(hs); f["hs_bytes_up"]=sum(r["size"] for r in hs if r["dir"]=="up"); f["hs_bytes_dn"]=sum(r["size"] for r in hs if r["dir"]=="dn")
    for k,v in zip(["up_sm","up_ss","up_smed"], stats([r["size"] for r in up])): f[k]=v
    for k,v in zip(["dn_sm","dn_ss","dn_smed"], stats([r["size"] for r in dn])): f[k]=v
    for k,v in zip(["up_im","up_is"], iat([r["t"] for r in up])): f[k]=v
    for k,v in zip(["dn_im","dn_is"], iat([r["t"] for r in dn])): f[k]=v
    return f

def load(ddir):
    man=[json.loads(l) for l in open(os.path.join(ddir,"manifest.jsonl"),encoding="utf-8") if l.strip()]
    ok=[m for m in man if m.get("ok")]
    rows=[]
    for m in ok:
        r = {"app": m["app"], "delay_ms": int(m.get("delay_ms", 0)), "cond": m.get("condition")}
        r.update(feat(ddir, m["flow_id"]))
        rows.append(r)
    return pd.DataFrame(rows)

df_eq = load(EQ)
df_sw = load(SW) if os.path.exists(os.path.join(SW, "manifest.jsonl")) else pd.DataFrame()

base = df_eq[df_eq["cond"] == "baseline"]
cols = [c for c in df_eq.columns if c not in ("app","delay_ms","cond")]
Xb = base[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
yb = base["app"].values
model = RandomForestClassifier(n_estimators=300, random_state=0)
model.fit(Xb, yb)

def boot_ci(ys, pred, n_boot=1000, seed=0):
    rng = np.random.RandomState(seed)
    n = len(ys)
    s = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        s.append(f1_score(ys[idx], pred[idx], average="macro"))
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

# in-distribution: 5-fold CV, report mean + fold-based CI
skf = StratifiedKFold(5, shuffle=True, random_state=0)
fold_scores = []
for tr, te in skf.split(Xb, yb):
    m = RandomForestClassifier(n_estimators=300, random_state=0)
    m.fit(Xb.iloc[tr], yb[tr])
    fold_scores.append(f1_score(yb[te], m.predict(Xb.iloc[te]), average="macro"))
in_dist = float(np.mean(fold_scores))
in_ci = [float(np.percentile(fold_scores, 2.5)), float(np.percentile(fold_scores, 97.5))]

points = [{"delay": 0, "f1": in_dist, "ci": in_ci, "n": len(base)}]
print(f"delay_ms  n_test  macro-F1  95% CI")
print(f"{0:>8}  {len(base):>6}  {in_dist:>8.3f}  [{in_ci[0]:.3f}, {in_ci[1]:.3f}]")
for d in [5,10,20,30,50,100]:
    sub = df_eq[df_eq["cond"] == "delay"] if d == 30 else df_sw[df_sw["delay_ms"] == d]
    if len(sub) == 0:
        continue
    Xs = sub[cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    ys = sub["app"].values
    pred = model.predict(Xs)
    f = float(f1_score(ys, pred, average="macro"))
    lo, hi = boot_ci(ys, pred)
    print(f"{d:>8}  {len(sub):>6}  {f:>8.3f}  [{lo:.3f}, {hi:.3f}]")
    points.append({"delay": d, "f1": f, "ci": [lo, hi], "n": len(sub)})

with open(os.path.join(REPO, "results", "delay_curve.json"), "w") as fh:
    json.dump({"points": points}, fh)
print("\nsaved delay_curve.json (with bootstrap CI)")
