#!/usr/bin/env python3
"""Mitigation experiment: can simple adaptation recover the cross-condition collapse?

Protocol (same as the paper): train on baseline flows, test on delay flows,
N=200 datagrams per direction, macro-F1.

Variants
  B0  raw features, random forest              (reproduce the reported 0.260)
  B1  size-only features (drop timing)
  B2  per-flow normalized timing (gap / flow median gap)
  B3  test-time z-normalisation using unlabeled target statistics
  B4  CORAL: align source covariance to the unlabeled target
  B5  importance weighting via a domain classifier
  B6  train on baseline + limited (imbalanced-label proxy for "impaired")
"""
import json, os, statistics as st
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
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


D = _corpus("data_equal")
N = 200
SEED = 0

HS = ["version_hdr","dcid_len","scid_len","hs_n_pkts","hs_bytes_up","hs_bytes_dn"]
SZ = ["up_sm","up_ss","up_smed","dn_sm","dn_ss","dn_smed"]
TM = ["up_im","up_is","dn_im","dn_is"]
EARLY = HS + SZ + TM

def traces(fid):
    p = os.path.join(D, "traces", fid + ".jsonl")
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def feats(fid):
    rows = traces(fid)
    up = [r for r in rows if r["dir"] == "up"][:N]
    dn = [r for r in rows if r["dir"] == "dn"][:N]
    hs = [r for r in rows if r.get("long")]
    f = {}
    f["version_hdr"] = 2 if any(r.get("version") == 1798521807 for r in hs) else (1 if any("version" in r for r in hs) else 0)
    dl = [r["dcid_len"] for r in hs if "dcid_len" in r]
    sl = [r["scid_len"] for r in hs if "scid_len" in r]
    f["dcid_len"] = st.mode(dl) if dl else 0
    f["scid_len"] = st.mode(sl) if sl else 0
    f["hs_n_pkts"] = len(hs)
    f["hs_bytes_up"] = sum(r["size"] for r in hs if r["dir"] == "up")
    f["hs_bytes_dn"] = sum(r["size"] for r in hs if r["dir"] == "dn")
    def s3(v): return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, st.median(v)) if v else (0.0,0.0,0.0)
    a = s3([r["size"] for r in up]); f["up_sm"],f["up_ss"],f["up_smed"] = a
    a = s3([r["size"] for r in dn]); f["dn_sm"],f["dn_ss"],f["dn_smed"] = a
    def i2(ts):
        if len(ts) < 2: return (0.0,0.0)
        g = [ts[i+1]-ts[i] for i in range(len(ts)-1)]
        return (st.mean(g), st.stdev(g) if len(g)>1 else 0.0)
    f["up_im"],f["up_is"] = i2([r["t"] for r in up])
    f["dn_im"],f["dn_is"] = i2([r["t"] for r in dn])
    # per-flow median gap, for the normalised-timing variant
    ug = [ (up[i+1]["t"]-up[i]["t"]) for i in range(len(up)-1) ] if len(up) > 1 else [0.0]
    f["_up_gap_med"] = float(np.median(ug)) if ug else 0.0
    return f

man = [json.loads(l) for l in open(os.path.join(D, "manifest.jsonl"), encoding="utf-8") if l.strip()]
ok = [m for m in man if m.get("ok")]
rows = []
for m in ok:
    f = feats(m["flow_id"])
    f["app"] = m["app"]; f["condition"] = m["condition"]
    rows.append(f)
df = pd.DataFrame(rows)
print("flows:", len(df), "conditions:", df.condition.value_counts().to_dict())

def rf():
    return RandomForestClassifier(n_estimators=300, random_state=SEED)

def macro(y, p):
    return f1_score(y, p, average="macro", zero_division=0)

B = df[df.condition == "baseline"]; Dl = df[df.condition == "delay"]; Lm = df[df.condition == "limited"]

def run(name, Xs, ys, Xt, yt, sample_weight=None):
    m = rf().fit(Xs, ys, sample_weight=sample_weight)
    s = macro(yt, m.predict(Xt))
    # in-distribution reference on the target condition (5-fold)
    ind = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xt, yt):
        mm = rf().fit(Xt[tr], yt[tr]); ind.append(macro(yt[te], mm.predict(Xt[te])))
    print(f"{name:34s} cross={s:.3f}   in-dist={np.mean(ind):.3f}")
    return s

res = {}
Xs0, ys0 = B[EARLY].values, B.app.values
Xt0, yt0 = Dl[EARLY].values, Dl.app.values

res["B0 raw"] = run("B0 raw features", Xs0, ys0, Xt0, yt0)

res["B1 size-only"] = run("B1 size-only", B[SZ].values, ys0, Dl[SZ].values, yt0)

# B2 per-flow normalised timing
d2 = df.copy()
for c in ["up_im","up_is","dn_im","dn_is"]:
    d2[c] = d2[c] / d2["_up_gap_med"].replace(0, np.nan)
d2 = d2.fillna(0.0)
res["B2 normalised timing"] = run("B2 per-flow normalised timing",
    d2[d2.condition=="baseline"][EARLY].values, ys0,
    d2[d2.condition=="delay"][EARLY].values, yt0)

# B3 test-time z-normalisation using unlabeled target stats
mu_s, sd_s = Xs0.mean(0), Xs0.std(0) + 1e-9
mu_t, sd_t = Xt0.mean(0), Xt0.std(0) + 1e-9
res["B3 TTN"] = run("B3 test-time z-norm (target stats)",
    (Xs0 - mu_t)/sd_t, ys0, (Xt0 - mu_t)/sd_t, yt0)

# B4 CORAL (align source covariance to target)
def coral(Xs, Xt, eps=1.0):
    Cs = np.cov(Xs, rowvar=False) + eps*np.eye(Xs.shape[1])
    Ct = np.cov(Xt, rowvar=False) + eps*np.eye(Xt.shape[1])
    def msqrt(M, inv=False):
        w, V = np.linalg.eigh(M)
        w = np.clip(w, 1e-9, None)
        w = 1/np.sqrt(w) if inv else np.sqrt(w)
        return (V * w) @ V.T
    return (Xs - Xs.mean(0)) @ msqrt(Cs, True) @ msqrt(Ct) + Xt.mean(0)
res["B4 CORAL"] = run("B4 CORAL", coral(Xs0, Xt0), ys0, Xt0, yt0)

# B5 importance weighting from a domain classifier
Xdom = np.vstack([Xs0, Xt0]); ydom = np.r_[np.zeros(len(Xs0)), np.ones(len(Xt0))]
lr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
    (Xdom - Xdom.mean(0))/(Xdom.std(0)+1e-9), ydom)
ps = lr.predict_proba((Xs0 - Xdom.mean(0))/(Xdom.std(0)+1e-9))[:,1]
w = np.clip(ps/(1-ps+1e-9), 0.1, 10.0)
res["B5 IW"] = run("B5 importance weighting", Xs0, ys0, Xt0, yt0, sample_weight=w)

# B6 train on baseline + limited
Xs6 = np.vstack([B[EARLY].values, Lm[EARLY].values])
ys6 = np.r_[B.app.values, Lm.app.values]
res["B6 +limited"] = run("B6 baseline+limited -> delay", Xs6, ys6, Xt0, yt0)

print("\nsummary:", {k: round(v,3) for k,v in res.items()})
json.dump({k: round(float(v),4) for k,v in res.items()},
          open(os.path.join(REPO, "results", "adapt_results.json"), "w"), indent=2)
