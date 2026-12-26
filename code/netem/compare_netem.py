#!/usr/bin/env python3
"""Compare kernel-level (netem) traces against the user-space relay run.

For every delay value supplied, reports:
  * per-flow mean up-direction gap (N=200) and its shift against the netem baseline
  * same-condition 5-fold macro-F1
  * cross-condition macro-F1 (train on the netem baseline, test on this delay)

Reference values from the relay run (data/controlled):
    baseline 1.56 ms -> 30 ms delay 5.07 ms (38.3 sigma)
    same-condition 0.954 +- 0.006 ; cross-condition 0.260

Usage:
    python compare_netem.py --base ../data/netem/base \
        --delay ../data/netem/d5:5 ../data/netem/d10:10 ../data/netem/d30:30 \
        --json ../results/results_netem.json
"""
import argparse, json, os, statistics as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

N = 200

def manifest(d):
    return [json.loads(l) for l in open(os.path.join(d, "manifest.jsonl"), encoding="utf-8") if l.strip()]

def trace(d, fid):
    return [json.loads(l) for l in open(os.path.join(d, "traces", fid + ".jsonl"), encoding="utf-8") if l.strip()]

def mean_gap(d, fid):
    ts = [r["t"] for r in trace(d, fid) if r["dir"] == "up"][:N]
    if len(ts) < 2:
        return None
    return float(np.mean([(ts[i+1]-ts[i])*1000.0 for i in range(len(ts)-1)]))

def feats(d, fid):
    rows = trace(d, fid)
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
    def s3(v): return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, st.median(v)) if v else (0.0, 0.0, 0.0)
    a = s3([r["size"] for r in up]); f["up_sm"], f["up_ss"], f["up_smed"] = a
    a = s3([r["size"] for r in dn]); f["dn_sm"], f["dn_ss"], f["dn_smed"] = a
    def i2(ts):
        if len(ts) < 2: return (0.0, 0.0)
        g = [ts[i+1]-ts[i] for i in range(len(ts)-1)]
        return (st.mean(g), st.stdev(g) if len(g) > 1 else 0.0)
    f["up_im"], f["up_is"] = i2([r["t"] for r in up])
    f["dn_im"], f["dn_is"] = i2([r["t"] for r in dn])
    return f

def frame(d, mans):
    return pd.DataFrame([feats(d, m["flow_id"]) for m in mans]).apply(pd.to_numeric, errors="coerce").fillna(0.0).values

def same_cond(X, y):
    sc = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
        m = RandomForestClassifier(n_estimators=300, random_state=0).fit(X[tr], y[tr])
        sc.append(f1_score(y[te], m.predict(X[te]), average="macro", zero_division=0))
    return float(np.mean(sc)), float(np.std(sc))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--delay", nargs="+", required=True,
                    help="pairs DIR:MS, e.g. ../data/netem/d5:5")
    ap.add_argument("--json", default="", help="write results to this JSON path")
    a = ap.parse_args()

    base = [m for m in manifest(a.base) if m.get("ok")]
    gb = np.array([g for g in (mean_gap(a.base, m["flow_id"]) for m in base) if g is not None])
    Xb = frame(a.base, base); yb = np.array([m["app"] for m in base])
    clf = RandomForestClassifier(n_estimators=300, random_state=0).fit(Xb, yb)

    print(f"netem baseline: n={len(gb)}  mean up-gap {gb.mean():.2f} ms (std {gb.std():.2f})")
    print("relay reference: 1.56 ms -> 5.07 ms at 30 ms, 38.3 sigma\n")
    print(f"{'delay':>6} {'gap(ms)':>9} {'sigma':>7} {'same-F1':>14} {'cross-F1':>9}")

    rows = []
    for spec in a.delay:
        d, _, ms = spec.rpartition(":")
        mans = [m for m in manifest(d) if m.get("ok")]
        gd = np.array([g for g in (mean_gap(d, m["flow_id"]) for m in mans) if g is not None])
        Xd = frame(d, mans); yd = np.array([m["app"] for m in mans])
        shift = abs(gd.mean() - gb.mean()) / (gb.std() or 1e-9)
        m1, s1 = same_cond(Xd, yd)
        cross = f1_score(yd, clf.predict(Xd), average="macro", zero_division=0)
        rows.append({"delay_ms": int(ms), "n": int(len(mans)),
                     "gap_ms": round(float(gd.mean()), 3),
                     "sigma_shift": round(float(shift), 1),
                     "same_condition_f1": round(m1, 3),
                     "same_condition_sd": round(s1, 3),
                     "cross_condition_f1": round(float(cross), 3)})
        print(f"{ms:>6} {gd.mean():>9.2f} {shift:>7.1f} {m1:>8.3f}+-{s1:<4.3f} {cross:>9.3f}")

    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)) or ".", exist_ok=True)
        json.dump({"baseline": {"n": int(len(gb)),
                                "mean_gap_ms": round(float(gb.mean()), 3),
                                "std_gap_ms": round(float(gb.std()), 3)},
                   "delays": rows,
                   "relay_reference": {"baseline_gap_ms": 1.56, "delay30_gap_ms": 5.07,
                                       "sigma_shift": 38.3, "same_condition_f1": 0.954,
                                       "cross_condition_f1": 0.260}},
                  open(a.json, "w"), indent=2)
        print(f"\nwrote {a.json}")

if __name__ == "__main__":
    main()
