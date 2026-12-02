#!/usr/bin/env python3
"""SCI-grade evidence: per-class metrics, confusion matrix, feature-family ablation,
paired significance tests, bootstrap CIs — on controlled (equal) and leaked data.
"""
import json, os, sys, statistics
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

V2 = 1798521807
N_CTRL = 200   # budget where signal exists on controlled data

def stats(v):
    if not v: return [0.0,0.0,0.0]
    return [round(statistics.mean(v),3),
            round(statistics.stdev(v),3) if len(v)>1 else 0.0,
            round(statistics.median(v),3)]
def iat(ts):
    if len(ts)<2: return [0.0,0.0]
    d=[ts[i+1]-ts[i] for i in range(len(ts)-1)]
    return [round(statistics.mean(d),5), round(statistics.stdev(d),5) if len(d)>1 else 0.0]
def quant(v):
    v=sorted(v); n=len(v)
    return [round(v[min(n-1,int(q*n))],3) for q in (0.25,0.5,0.75,0.9)] if n else [0.0]*4
def cv(ts):
    if len(ts)<3: return 0.0
    d=[ts[i+1]-ts[i] for i in range(len(ts)-1)]
    m=statistics.mean(d); return round(statistics.stdev(d)/m,4) if m>0 else 0.0

def feat(ddir, flow_id, N):
    rows=[json.loads(l) for l in open(os.path.join(ddir,"traces",flow_id+".jsonl"),encoding="utf-8") if l.strip()]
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
    for k,v in zip(["up_q25","up_q50","up_q75","up_q90"], quant([r["size"] for r in up])): f[k]=v
    for k,v in zip(["dn_q25","dn_q50","dn_q75","dn_q90"], quant([r["size"] for r in dn])): f[k]=v
    f["up_cv"]=cv([r["t"] for r in up]); f["dn_cv"]=cv([r["t"] for r in dn])
    return f

HS = ["version_hdr","dcid_len","scid_len","hs_n_pkts","hs_bytes_up","hs_bytes_dn"]
SZ = ["up_sm","up_ss","up_smed","dn_sm","dn_ss","dn_smed"]
TM = ["up_im","up_is","dn_im","dn_is"]
ALL = HS+SZ+TM
ROB = HS+["up_q25","up_q50","up_q75","up_q90","dn_q25","dn_q50","dn_q75","dn_q90","up_cv","dn_cv"]

def load(ddir, N):
    man=[json.loads(l) for l in open(os.path.join(ddir,"manifest.jsonl"),encoding="utf-8") if l.strip()]
    ok=[m for m in man if m.get("ok")]
    X=pd.DataFrame([feat(ddir,m["flow_id"],N) for m in ok]).apply(pd.to_numeric,errors="coerce").fillna(0.0)
    y=pd.Series([m["app"] for m in ok]); cond=pd.Series([m["condition"] for m in ok])
    return X,y,cond

def cv_fold_f1(X, y, cols, seed=0, k=5):
    skf=StratifiedKFold(k,shuffle=True,random_state=seed)
    fold=[]; oof=np.zeros(len(y),dtype=object)
    for tr,te in skf.split(X,y):
        m=RandomForestClassifier(n_estimators=300,random_state=seed)
        m.fit(X.iloc[tr][cols], y.iloc[tr])
        p=m.predict(X.iloc[te][cols]); oof[te]=p
        fold.append(f1_score(y.iloc[te], p, average="macro"))
    return fold, oof

def boot_ci(y, pred, B=2000, seed=0):
    rng=np.random.default_rng(seed); vals=[]
    n=len(y)
    for _ in range(B):
        idx=rng.integers(0,n,n)
        vals.append(f1_score(np.asarray(y)[idx], np.asarray(pred)[idx], average="macro"))
    return float(np.percentile(vals,2.5)), float(np.percentile(vals,97.5))

def main():
    print("="*70)
    print("CONTROLLED (equal-volume), N=200")
    Xc,yc,cc = load(sys.argv[1], N_CTRL)
    # per-class + confusion for ALL
    folds, oof = cv_fold_f1(Xc, yc, ALL)
    print(f"ALL 5-fold macro-F1: mean={np.mean(folds):.3f} std={np.std(folds):.3f}")
    lo,hi = boot_ci(yc, oof); print(f"bootstrap 95% CI: [{lo:.3f}, {hi:.3f}]")
    prec,rec,f1s,sup = precision_recall_fscore_support(yc, oof, labels=sorted(yc.unique()))
    print("per-class: class P R F1 support")
    for lab,p,r,f,s in zip(sorted(yc.unique()), prec, rec, f1s, sup):
        print(f"  {lab:12s} {p:.3f} {r:.3f} {f:.3f} {s}")
    cm = confusion_matrix(yc, oof, labels=sorted(yc.unique()))
    print("confusion matrix (rows=true, cols=pred):", sorted(yc.unique()))
    print(cm)
    # ablation
    print("\nABLATION (N=200 controlled), macro-F1:")
    for name, cols in [("handshake",HS),("size",SZ),("timing",TM),("all-early",ALL),("robust",ROB)]:
        f,_ = cv_fold_f1(Xc,yc,cols)
        print(f"  {name:10s} {np.mean(f):.3f}+-{np.std(f):.3f}")
    # paired tests ALL vs each (paired by fold)
    from scipy import stats as st
    fall,_ = cv_fold_f1(Xc,yc,ALL)
    print("\nPAIRED t-test (ALL vs subset, by fold):")
    for name, cols in [("handshake",HS),("size",SZ),("timing",TM),("robust",ROB)]:
        f,_ = cv_fold_f1(Xc,yc,cols)
        t,p = st.ttest_rel(fall,f)
        print(f"  ALL vs {name:10s} t={t:+.2f} p={p:.4f}")

    print("\n"+"="*70)
    print("LEAKED (original), N=10")
    Xl,yl,cl = load(sys.argv[2], 10)
    f10,_ = cv_fold_f1(Xl,yl,ALL)
    print(f"ALL 5-fold macro-F1: mean={np.mean(f10):.3f} std={np.std(f10):.3f}")

if __name__=="__main__":
    main()
