#!/usr/bin/env python3
"""Window scan: early classification macro-F1 vs observation budget N.
Re-extracts early features from traces at N = 10,20,50,100,200,500 datagrams/direction.
"""
import json, os, sys, statistics
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
import lightgbm as lgb

DDIR = sys.argv[1]
V2 = 1798521807

def stats(v):
    if not v: return [0.0, 0.0, 0.0]
    return [round(statistics.mean(v),3),
            round(statistics.stdev(v),3) if len(v)>1 else 0.0,
            round(statistics.median(v),3)]

def iat(ts):
    if len(ts)<2: return [0.0,0.0]
    d=[ts[i+1]-ts[i] for i in range(len(ts)-1)]
    return [round(statistics.mean(d),5), round(statistics.stdev(d),5) if len(d)>1 else 0.0]

def feat(flow_id, N):
    rows=[json.loads(l) for l in open(os.path.join(DDIR,"traces",flow_id+".jsonl"),encoding="utf-8") if l.strip()]
    up=[r for r in rows if r["dir"]=="up"][:N]
    dn=[r for r in rows if r["dir"]=="dn"][:N]
    hs=[r for r in rows if r.get("long")]
    f={}
    f["version_hdr"]=2 if any(r.get("version")==V2 for r in hs) else (1 if any("version" in r for r in hs) else 0)
    f["dcid_len"]=statistics.mode([r["dcid_len"] for r in hs if "dcid_len" in r]) if [r for r in hs if "dcid_len" in r] else 0
    f["scid_len"]=statistics.mode([r["scid_len"] for r in hs if "scid_len" in r]) if [r for r in hs if "scid_len" in r] else 0
    f["hs_n_pkts"]=len(hs)
    f["hs_bytes_up"]=sum(r["size"] for r in hs if r["dir"]=="up")
    f["hs_bytes_dn"]=sum(r["size"] for r in hs if r["dir"]=="dn")
    for k,v in zip(["up_sm","up_ss","up_smed"], stats([r["size"] for r in up])): f[k]=v
    for k,v in zip(["dn_sm","dn_ss","dn_smed"], stats([r["size"] for r in dn])): f[k]=v
    for k,v in zip(["up_im","up_is"], iat([r["t"] for r in up])): f[k]=v
    for k,v in zip(["dn_im","dn_is"], iat([r["t"] for r in dn])): f[k]=v
    return f

def main():
    man=[json.loads(l) for l in open(os.path.join(DDIR,"manifest.jsonl"),encoding="utf-8") if l.strip()]
    ok=[m for m in man if m.get("ok")]
    y=pd.Series([m["app"] for m in ok])
    Ns=[10,20,50,100,200,500]
    print(f"flows={len(ok)}")
    print("N\tLR\tRF\tLightGBM")
    for N in Ns:
        X=pd.DataFrame([feat(m["flow_id"],N) for m in ok]).apply(pd.to_numeric,errors="coerce").fillna(0.0)
        cv=StratifiedKFold(5,shuffle=True,random_state=0)
        lr=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
        rf=RandomForestClassifier(n_estimators=300,random_state=0)
        gb=lgb.LGBMClassifier(n_estimators=200,learning_rate=0.03,num_leaves=15,max_depth=4,
                              min_child_samples=20,reg_lambda=1.0,reg_alpha=0.1,random_state=0,verbosity=-1)
        res=[]
        for m in [lr,rf,gb]:
            s=cross_val_score(m,X,y,cv=cv,scoring="f1_macro",n_jobs=1)
            res.append(f"{np.mean(s):.3f}")
        print(f"{N}\t{res[0]}\t{res[1]}\t{res[2]}")

if __name__=="__main__":
    main()
