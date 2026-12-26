#!/usr/bin/env python3
"""Second-implementation analysis: does the volume-leakage result reproduce on
quic-go + HTTP/3?

Reads <DATA>/traces/*.jsonl plus manifest.jsonl, extracts the same early
features as features.py at a given observation budget N, then runs 5-fold
stratified CV with the random forest of the first study.

Usage:
  python analyze2.py <DATA> [N]
"""
import json, os, statistics as st, sys
from collections import Counter

import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

DATA = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10

HS = ["version_hdr", "dcid_len", "scid_len", "hs_n_pkts", "hs_bytes_up", "hs_bytes_dn"]
SZ = ["up_sm", "up_ss", "up_smed", "dn_sm", "dn_ss", "dn_smed"]
TM = ["up_im", "up_is", "dn_im", "dn_is"]
VOL = ["n_up", "n_dn", "bytes_up", "bytes_dn"]
EARLY = HS + SZ + TM

V2 = 1798521807


def feats(fid):
    rows = [json.loads(l) for l in open(os.path.join(DATA, "traces", fid + ".jsonl"), encoding="utf-8") if l.strip()]
    if not rows:
        return None
    up = [r for r in rows if r["dir"] == "up"][:N]
    dn = [r for r in rows if r["dir"] == "dn"][:N]
    f = {}
    f["n_up"], f["n_dn"] = len(up), len(dn)
    f["bytes_up"], f["bytes_dn"] = sum(r["size"] for r in up), sum(r["size"] for r in dn)

    ver = next((r["version"] for r in rows if r.get("long") and "version" in r), None)
    f["version_hdr"] = 2 if ver == V2 else (1 if ver is not None else 0)

    long_up = [r for r in up if r.get("long")]
    dl = [r["dcid_len"] for r in long_up if "dcid_len" in r]
    sl = [r["scid_len"] for r in long_up if "scid_len" in r]
    f["dcid_len"] = st.mode(dl) if dl else 0
    f["scid_len"] = st.mode(sl) if sl else 0

    first_short = next((i for i, r in enumerate(rows) if not r.get("long")), len(rows))
    hs = rows[:first_short]
    f["hs_n_pkts"] = len(hs)
    f["hs_bytes_up"] = sum(r["size"] for r in hs if r["dir"] == "up")
    f["hs_bytes_dn"] = sum(r["size"] for r in hs if r["dir"] == "dn")

    def s3(v):
        if not v:
            return (0.0, 0.0, 0.0)
        return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, st.median(v))

    a = s3([r["size"] for r in up]); f["up_sm"], f["up_ss"], f["up_smed"] = a
    a = s3([r["size"] for r in dn]); f["dn_sm"], f["dn_ss"], f["dn_smed"] = a

    def i2(ts):
        if len(ts) < 2:
            return (0.0, 0.0)
        g = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
        return (st.mean(g), st.stdev(g) if len(g) > 1 else 0.0)

    f["up_im"], f["up_is"] = i2([r["t"] for r in up])
    f["dn_im"], f["dn_is"] = i2([r["t"] for r in dn])
    return f


man = [json.loads(l) for l in open(os.path.join(DATA, "manifest.jsonl"), encoding="utf-8") if l.strip()]
rows = []
skipped = 0
for m in man:
    if m.get("ok") is False or m.get("rc", 0) != 0:
        skipped += 1
        continue
    f = feats(m["flow_id"])
    if f is None:
        skipped += 1
        continue
    f["app"] = m["app"]; f["condition"] = m["condition"]; f["profile"] = m["profile"]
    rows.append(f)

df = pd.DataFrame(rows)
print(f"N={N}  flows={len(df)} (skipped {skipped})")
print("by profile:", df.profile.value_counts().to_dict())
print("by app     :", df.app.value_counts().to_dict())
print("by cond    :", df.condition.value_counts().to_dict())


def cv_macro(cols, sub):
    X, y = sub[cols].values, sub.app.values
    if len(set(y)) < 2:
        return float("nan"), float("nan")
    k = min(5, min(Counter(y).values()))
    if k < 2:
        return float("nan"), float("nan")
    sc = []
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=0).split(X, y):
        m = RandomForestClassifier(n_estimators=300, random_state=0).fit(X[tr], y[tr])
        sc.append(f1_score(y[te], m.predict(X[te]), average="macro", zero_division=0))
    return float(np.mean(sc)), float(np.std(sc))


print("\n{:<28} {:>18} {:>18}".format("setting", "full (HS+SZ+TM)", "volume-only (4)"))
res = {}
for prof, label in (("original", "leaked (volume-confounded)"), ("equal", "controlled (volume-equalised)")):
    sub = df[df.profile == prof]
    a, sa = cv_macro(EARLY, sub)
    b, sb = cv_macro(VOL, sub)
    res[prof] = {"full": a, "full_std": sa, "vol": b, "vol_std": sb, "n": len(sub)}
    print("{:<28} {:>10.3f}±{:<6.3f} {:>10.3f}±{:<6.3f}".format(label, a, sa, b, sb))

print("\nby condition (profile=original):")
for c in sorted(df.condition.unique()):
    sub = df[(df.profile == "original") & (df.condition == c)]
    a, sa = cv_macro(EARLY, sub)
    print(f"  {c:<10} n={len(sub):3d}  full={a:.3f}±{sa:.3f}")

json.dump(res, open(os.path.join(DATA, f"summary_N{N}.json"), "w"), indent=2)
print("\nwrote", os.path.join(DATA, f"summary_N{N}.json"))
