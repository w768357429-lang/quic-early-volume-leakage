#!/usr/bin/env python3
"""Reproduce the analyses whose outputs ship in results/.

  * volume-only baselines
  * label-permutation null model
  * ablation + Holm correction over 4 contrasts
  * three CV schemes
        instance-level       5-fold stratified
        repeat-grouped       leave-one-repeat-index-out
        leave-one-cell-out   hold out a whole (app, condition) cell

For every scheme we report BOTH the pooled out-of-fold macro-F1 and the
fold mean.  The pooled value is the meaningful one for leave-one-cell-out,
because a single held-out cell contains only one class, so a per-fold
macro-F1 over four classes is degenerate.

Usage:  python repro_extras.py [--perm 100]
"""
import argparse, json, os, statistics as st
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, recall_score
from scipy import stats as sps

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D_LEAK = os.environ.get("DATA_LEAKED", os.path.join(REPO, "data", "leaked"))
D_CTRL = os.environ.get("DATA_CONTROLLED", os.path.join(REPO, "data", "controlled"))
N_EARLY, N_BUDGET, SEED = 10, 200, 0

HS = ["version_hdr", "dcid_len", "scid_len", "hs_n_pkts", "hs_bytes_up", "hs_bytes_dn"]
SZ = ["up_sm", "up_ss", "up_smed", "dn_sm", "dn_ss", "dn_smed"]
TM = ["up_im", "up_is", "dn_im", "dn_is"]
EARLY = HS + SZ + TM
ROB = HS + ["up_q25", "up_q50", "up_q75", "up_q90",
            "dn_q25", "dn_q50", "dn_q75", "dn_q90", "up_cv", "dn_cv"]

def manifest(d):
    return [json.loads(l) for l in open(os.path.join(d, "manifest.jsonl"), encoding="utf-8") if l.strip()]

def trace(d, fid):
    return [json.loads(l) for l in open(os.path.join(d, "traces", fid + ".jsonl"), encoding="utf-8") if l.strip()]

def _s3(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, st.median(v)) if v else (0.0, 0.0, 0.0)

def _i2(ts):
    if len(ts) < 2:
        return (0.0, 0.0)
    g = [ts[i+1] - ts[i] for i in range(len(ts)-1)]
    return (st.mean(g), st.stdev(g) if len(g) > 1 else 0.0)

def feats(d, fid, N):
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
    a = _s3([r["size"] for r in up]); f["up_sm"], f["up_ss"], f["up_smed"] = a
    a = _s3([r["size"] for r in dn]); f["dn_sm"], f["dn_ss"], f["dn_smed"] = a
    f["up_im"], f["up_is"] = _i2([r["t"] for r in up])
    f["dn_im"], f["dn_is"] = _i2([r["t"] for r in dn])
    for tag, seq in (("up", up), ("dn", dn)):
        v = np.array([r["size"] for r in seq], float)
        for q in (25, 50, 75, 90):
            f[f"{tag}_q{q}"] = float(np.percentile(v, q)) if len(v) else 0.0
    for tag, seq in (("up", up), ("dn", dn)):
        mu, sd = _i2([r["t"] for r in seq])
        f[f"{tag}_cv"] = sd / mu if mu else 0.0
    return f

def vol_prefix(d, fid, N):
    rows = trace(d, fid)
    up = [r for r in rows if r["dir"] == "up"][:N]
    dn = [r for r in rows if r["dir"] == "dn"][:N]
    return {"v_up_bytes": sum(r["size"] for r in up), "v_dn_bytes": sum(r["size"] for r in dn),
            "v_up_n": len(up), "v_dn_n": len(dn)}

def frame(d, mans, N, kind):
    df = pd.DataFrame([vol_prefix(d, m["flow_id"], N) if kind == "vol" else feats(d, m["flow_id"], N)
                       for m in mans]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return df

def splits_for(X, y, groups=None):
    if groups is None:
        return list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
    g = np.asarray(groups)
    return [(np.where(g != u)[0], np.where(g == u)[0]) for u in sorted(set(g))]

def oof(X, y, groups=None):
    X = np.asarray(X, float); y = np.asarray(y)
    sp = splits_for(X, y, groups)
    pred = np.empty(len(y), dtype=object)
    for tr, te in sp:
        if len(tr) == 0 or len(te) == 0:
            continue
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return np.array([str(v) for v in pred]), sp

def summarise(pred, y, sp):
    pooled = f1_score(y, pred, average="macro", zero_division=0)
    per = [f1_score(y[te], pred[te], average="macro", zero_division=0)
           for _, te in sp if len(te)]
    return {"pooled": round(float(pooled), 3),
            "fold_mean": round(float(np.mean(per)), 3),
            "fold_sd": round(float(np.std(per)), 3),
            "n_folds": len(per)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=100)
    a = ap.parse_args()
    res, folds = {}, {}

    leak = [m for m in manifest(D_LEAK) if m.get("ok")]
    ctrl = [m for m in manifest(D_CTRL) if m.get("ok")]
    yl = np.array([m["app"] for m in leak])
    yc = np.array([m["app"] for m in ctrl])

    # ---------- 1. volume-only ----------
    Xl_e = frame(D_LEAK, leak, N_EARLY, "early")[EARLY].values
    Xl_v = frame(D_LEAK, leak, N_EARLY, "vol").values
    Xc_v = frame(D_CTRL, ctrl, N_EARLY, "vol").values
    s_pred, s_sp = oof(Xl_e, yl); s = summarise(s_pred, yl, s_sp)
    v_pred, v_sp = oof(Xl_v, yl); v = summarise(v_pred, yl, v_sp)
    vc_pred, vc_sp = oof(Xc_v, yc); vc = summarise(vc_pred, yc, vc_sp)
    res["volume_only"] = {"leaked_early_full": s, "leaked_volume_only": v, "controlled_volume_only": vc}
    print("volume-only  leaked full %s | leaked vol-only %s | ctrl vol-only %s"
          % (s["fold_mean"], v["fold_mean"], vc["fold_mean"]))

    # ---------- 2. permutation ----------
    dfall = frame(D_CTRL, ctrl, N_BUDGET, "early")
    dfc = dfall[EARLY]
    Xc = dfc.values
    p_pred, p_sp = oof(Xc, yc); real = summarise(p_pred, yc, p_sp)
    folds["instance_level"] = [{"n_train": int(len(tr)), "n_test": int(len(te)),
                                "test_idx": te.tolist()} for tr, te in p_sp]
    rng = np.random.default_rng(0)
    perm = []
    for _ in range(a.perm):
        yp = rng.permutation(yc)
        pr, _sp = oof(Xc, yp)
        perm.append(f1_score(yp, pr, average="macro", zero_division=0))
    perm = np.array(perm)
    res["permutation"] = {"observed": real["pooled"], "perm_mean": round(float(perm.mean()), 3),
                          "perm_p95": round(float(np.percentile(perm, 95)), 3),
                          "perm_max": round(float(perm.max()), 3), "n_perm": a.perm}
    print("permutation  observed %s | null mean %.3f p95 %.3f max %.3f (%d shuffles)"
          % (real["pooled"], perm.mean(), np.percentile(perm, 95), perm.max(), a.perm))

    # ---------- 3. ablation + Holm over four contrasts ----------
    sets = {"handshake": dfc[HS].values, "timing": dfc[TM].values, "size": dfc[SZ].values,
            "candidate robust": dfall[ROB].values, "all early": Xc}
    sc = {}
    for k, v_ in sets.items():
        pr, sp = oof(v_, yc)
        sc[k] = [f1_score(yc[te], pr[te], average="macro", zero_division=0) for _, te in sp if len(te)]
    base = np.array(sc["all early"])
    raw = {}
    for k in ["handshake", "timing", "size", "candidate robust"]:
        _, p = sps.ttest_rel(np.array(sc[k]), base)
        raw[k] = float(p)
    order = sorted(raw, key=raw.get)
    m = len(order); prev = 0.0; holm = {}
    for i, k in enumerate(order):
        prev = min(1.0, max(prev, (m - i) * raw[k]))
        holm[k] = prev
    res["ablation"] = {k: {"f1": round(float(np.mean(v_)), 3), "sd": round(float(np.std(v_)), 3),
                           "p_raw": (raw[k] if k in raw else None),
                           "p_holm": (holm[k] if k in holm else None)} for k, v_ in sc.items()}
    for k in ["handshake", "timing", "size", "candidate robust", "all early"]:
        v_ = np.array(sc[k])
        print("  %-17s %.3f+-%.3f  p_raw=%s  p_holm=%s"
              % (k, v_.mean(), v_.std(),
                 ("%.2e" % raw[k]) if k in raw else "--",
                 ("%.2e" % holm[k]) if k in holm else "--"))

    # ---------- 4. CV schemes ----------
    rep_g = np.array([m["repeat"] for m in ctrl])
    cell_g = np.array([f'{m["app"]}|{m["condition"]}' for m in ctrl])

    inst_pred, inst_sp = oof(Xc, yc)
    rep_pred, rep_sp = oof(Xc, yc, rep_g)
    cell_pred, cell_sp = oof(Xc, yc, cell_g)
    folds["repeat_grouped"] = [{"n_train": int(len(tr)), "n_test": int(len(te)),
                                "test_idx": te.tolist()} for tr, te in rep_sp]
    folds["leave_one_cell_out"] = [{"cell": str(u), "n_train": int(len(tr)), "n_test": int(len(te)),
                                    "test_idx": te.tolist()}
                                   for u, (tr, te) in zip(sorted(set(cell_g)), cell_sp)]

    res["cv_variants"] = {
        "instance_level": summarise(inst_pred, yc, inst_sp),
        "repeat_grouped": summarise(rep_pred, yc, rep_sp),
        "leave_one_cell_out": summarise(cell_pred, yc, cell_sp),
        "n_cells": int(len(set(cell_g))),
    }
    for k in ["instance_level", "repeat_grouped", "leave_one_cell_out"]:
        d = res["cv_variants"][k]
        print("CV %-20s pooled=%.3f  fold_mean=%.3f+-%.3f" % (k, d["pooled"], d["fold_mean"], d["fold_sd"]))

    out = os.path.join(REPO, "results")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "results_extras.json"), "w"), indent=2)
    json.dump(folds, open(os.path.join(out, "results_folds.json"), "w"))
    print("\nwrote results_extras.json / results_folds.json")

if __name__ == "__main__":
    main()
