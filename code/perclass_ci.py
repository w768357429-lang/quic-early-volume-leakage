#!/usr/bin/env python3
"""Per-class precision/recall/F1 at N=200 with bootstrap 95% CIs.
Uses out-of-fold predictions from 5-fold CV (RF), then resamples flows."""
import json, os, sys, statistics
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_recall_fscore_support

DDIR = sys.argv[1]
V2 = 1798521807
N = 200
B = 2000

def stats(v):
    if not v: return [0.0,0.0,0.0]
    return [round(statistics.mean(v),3), round(statistics.stdev(v),3) if len(v)>1 else 0.0, round(statistics.median(v),3)]
def iat(ts):
    if len(ts)<2: return [0.0,0.0]
    d=[ts[i+1]-ts[i] for i in range(len(ts)-1)]
    return [round(statistics.mean(d),5), round(statistics.stdev(d),5) if len(d)>1 else 0.0]
def feat(flow_id, N):
    rows=[json.loads(l) for l in open(os.path.join(DDIR,"traces",flow_id+".jsonl"),encoding="utf-8") if l.strip()]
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

man=[json.loads(l) for l in open(os.path.join(DDIR,"manifest.jsonl"),encoding="utf-8") if l.strip()]
ok=[m for m in man if m.get("ok")]
y=np.array([m["app"] for m in ok])
X=pd.DataFrame([feat(m["flow_id"],N) for m in ok]).apply(pd.to_numeric,errors="coerce").fillna(0.0)
classes=sorted(set(y))
skf=StratifiedKFold(5,shuffle=True,random_state=0)
oof=np.empty(len(y),dtype=object)
for tr,te in skf.split(X,y):
    m=RandomForestClassifier(n_estimators=300,random_state=0)
    m.fit(X.iloc[tr],y[tr])
    oof[te]=m.predict(X.iloc[te])

print(f"flows={len(y)} classes={classes}")
rng=np.random.default_rng(0)
for ci,c in enumerate(classes):
    mask = (y==c)
    p,r,f1,_ = precision_recall_fscore_support(y==c, oof==c, average="binary", zero_division=0)
    # bootstrap over flows
    bp,br,bf=[],[],[]
    n=len(y)
    for _ in range(B):
        idx=rng.integers(0,n,n)
        yy=(y[idx]==c); pp=(oof[idx]==c)
        if yy.sum()==0: continue
        pv,rv,fv,_=precision_recall_fscore_support(yy,pp,average="binary",zero_division=0)
        bp.append(pv); br.append(rv); bf.append(fv)
    print(f"{c:12s} P={p:.3f} [{np.percentile(bp,2.5):.3f},{np.percentile(bp,97.5):.3f}]  "
          f"R={r:.3f} [{np.percentile(br,2.5):.3f},{np.percentile(br,97.5):.3f}]  "
          f"F1={f1:.3f} [{np.percentile(bf,2.5):.3f},{np.percentile(bf,97.5):.3f}]")
