#!/usr/bin/env python3
"""CORAL domain adaptation across condition pairs with bootstrap intervals.

  * sanity control: baseline -> baseline (same distribution) with and without CORAL
  * all condition pairs, raw vs CORAL
  * bootstrap 95% CI over test flows for the cross-condition macro-F1
  * CORAL combined with the candidate robust feature set
"""
import json, os, statistics as st
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
WS = REPO
CORPUS = os.environ.get("QUIC_CT_WS")   # optional: author's corpus root
if CORPUS:
    WS = CORPUS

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


D = _corpus("data_equal"); N = 200; SEED = 0
HS = ["version_hdr","dcid_len","scid_len","hs_n_pkts","hs_bytes_up","hs_bytes_dn"]
SZ = ["up_sm","up_ss","up_smed","dn_sm","dn_ss","dn_smed"]
TM = ["up_im","up_is","dn_im","dn_is"]
EARLY = HS + SZ + TM

def feats(fid):
    rows = [json.loads(l) for l in open(os.path.join(D,"traces",fid+".jsonl"), encoding="utf-8") if l.strip()]
    up = [r for r in rows if r["dir"]=="up"][:N]; dn = [r for r in rows if r["dir"]=="dn"][:N]
    hs = [r for r in rows if r.get("long")]
    f = {}
    f["version_hdr"] = 2 if any(r.get("version")==1798521807 for r in hs) else (1 if any("version" in r for r in hs) else 0)
    dl=[r["dcid_len"] for r in hs if "dcid_len" in r]; sl=[r["scid_len"] for r in hs if "scid_len" in r]
    f["dcid_len"]=st.mode(dl) if dl else 0; f["scid_len"]=st.mode(sl) if sl else 0
    f["hs_n_pkts"]=len(hs)
    f["hs_bytes_up"]=sum(r["size"] for r in hs if r["dir"]=="up"); f["hs_bytes_dn"]=sum(r["size"] for r in hs if r["dir"]=="dn")
    def s3(v): return (st.mean(v), st.stdev(v) if len(v)>1 else 0., st.median(v)) if v else (0.,0.,0.)
    a=s3([r["size"] for r in up]); f["up_sm"],f["up_ss"],f["up_smed"]=a
    a=s3([r["size"] for r in dn]); f["dn_sm"],f["dn_ss"],f["dn_smed"]=a
    def i2(ts):
        if len(ts)<2: return (0.,0.)
        g=[ts[i+1]-ts[i] for i in range(len(ts)-1)]
        return (st.mean(g), st.stdev(g) if len(g)>1 else 0.)
    f["up_im"],f["up_is"]=i2([r["t"] for r in up]); f["dn_im"],f["dn_is"]=i2([r["t"] for r in dn])
    # robust extras
    for tag,seq in (("up",up),("dn",dn)):
        v=np.array([r["size"] for r in seq],float)
        for q in (25,50,75,90): f[f"{tag}_q{q}"]=float(np.percentile(v,q)) if len(v) else 0.
    for tag,seq in (("up",up),("dn",dn)):
        mu,sd=i2([r["t"] for r in seq]); f[f"{tag}_cv"]=sd/mu if mu else 0.
    return f

man=[json.loads(l) for l in open(os.path.join(D,"manifest.jsonl"),encoding="utf-8") if l.strip()]
rows=[]
for m in man:
    if not m.get("ok"): continue
    f=feats(m["flow_id"]); f["app"]=m["app"]; f["condition"]=m["condition"]; rows.append(f)
df=pd.DataFrame(rows)
ROB = HS + [f"{t}_q{q}" for t in ("up","dn") for q in (25,50,75,90)] + ["up_cv","dn_cv"]

def coral(Xs, Xt, eps=1.0):
    Cs=np.cov(Xs,rowvar=False)+eps*np.eye(Xs.shape[1]); Ct=np.cov(Xt,rowvar=False)+eps*np.eye(Xt.shape[1])
    def m(M,inv=False):
        w,V=np.linalg.eigh(M); w=np.clip(w,1e-9,None); w=1/np.sqrt(w) if inv else np.sqrt(w)
        return (V*w)@V.T
    return (Xs-Xs.mean(0))@m(Cs,True)@m(Ct)+Xt.mean(0)

def boot(y,p,n=1000,seed=0):
    rng=np.random.default_rng(seed); idx=np.arange(len(y)); vals=[]
    for _ in range(n):
        b=rng.choice(idx,len(idx),replace=True)
        if len(set(y[b]))<2: continue
        vals.append(f1_score(y[b],p[b],average="macro",zero_division=0))
    return float(np.percentile(vals,2.5)), float(np.percentile(vals,97.5))

def evaluate(cols, src, tgt, use_coral, label):
    S=df[df.condition==src]; T=df[df.condition==tgt]
    Xs=S[cols].values; ys=S.app.values; Xt=T[cols].values; yt=T.app.values
    m=RandomForestClassifier(n_estimators=300,random_state=SEED)
    if use_coral:
        Xs2=coral(Xs,Xt); m.fit(Xs2,ys)
    else:
        m.fit(Xs,ys)
    p=m.predict(Xt); f1=f1_score(yt,p,average="macro",zero_division=0)
    lo,hi=boot(yt,p)
    print(f"  {label:34s} F1={f1:.3f}  CI[{lo:.3f},{hi:.3f}]  n_train={len(ys)} n_test={len(yt)}")
    return f1,lo,hi

print("=== sanity: same-distribution control (baseline -> baseline) ===")
evaluate(EARLY,"baseline","baseline",False,"raw, no CORAL")
evaluate(EARLY,"baseline","baseline",True, "CORAL (should not inflate)")

print("\n=== all condition pairs, raw vs CORAL ===")
pairs=[("baseline","delay"),("baseline","limited"),("delay","baseline"),("delay","limited"),("limited","delay"),("limited","baseline")]
out={}
for s,t in pairs:
    a=evaluate(EARLY,s,t,False,f"raw    {s}->{t}")
    b=evaluate(EARLY,s,t,True, f"CORAL  {s}->{t}")
    out[f"{s}->{t}"]={"raw":round(a[0],3),"coral":round(b[0],3),
                      "coral_ci":[round(b[1],3),round(b[2],3)]}
    print()

print("=== CORAL + candidate robust feature set ===")
out["robust_coral"]={}
for s,t in [("baseline","delay"),("baseline","limited")]:
    f1,lo,hi=evaluate(ROB,s,t,True,f"robust+CORAL {s}->{t}")
    out["robust_coral"][f"{s}->{t}"]={"f1":round(f1,3),"ci":[round(lo,3),round(hi,3)]}

json.dump(out,open(os.path.join(WS,"results","adapt_results2.json"),"w"),indent=2)
print("\nwrote adapt_results2.json")
