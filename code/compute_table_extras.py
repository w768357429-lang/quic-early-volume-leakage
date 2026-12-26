#!/usr/bin/env python3
"""Compute supplementary statistics for PDF Table 6, Table 12 and Section 6.2.

Writes results/table_extras.json with:
  * ablation_N200: fold macro-F1 scores, mean/std, raw paired t-test p-values
    against the full 16-feature set, and Holm-adjusted p-values across the four
    contrasts (handshake, timing, size, candidate robust) -- Table 6.
  * loco_v1_cell_ci: leave-one-cell-out pooled macro-F1 on the v1-only controlled
    subset at N = 200 with a 12-cell cluster-bootstrap 95% CI -- Table 12 row 6.
  * permutation_controlled_N200: label-permutation null model (default 100
    permutations) on the full 16-feature set at N = 200 under fixed canonical
    5-fold stratified splits.

All point estimates and p-values are computed from the traces; nothing is
hardcoded from the manuscript.

Usage:
    python code/compute_table_extras.py [--perm 100] [--ws <workspace_root>]
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats as sps
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import ALL, HS, SZ, TM, VOL, feat  # noqa: E402

SEED = 0
CONDS = ["baseline", "delay", "limited"]
ROB = HS + ["up_q25", "up_q50", "up_q75", "up_q90",
            "dn_q25", "dn_q50", "dn_q75", "dn_q90", "up_cv", "dn_cv"]


def corpus_dir(ws, name):
    cands = [
        os.path.join(ws, name),
        os.path.join(ws, "data", name),
    ]
    alias = {"data_equal": "controlled", "data": "leaked"}
    if name in alias:
        cands.extend([os.path.join(ws, "data", alias[name]), os.path.join(ws, alias[name])])
    for c in cands:
        if os.path.exists(os.path.join(c, "manifest.jsonl")):
            return c
    raise FileNotFoundError(
        f"manifest.jsonl not found for {name}; checked {cands}. "
        f"Set --ws or QUIC_CT_WS to the corpus root.")


def load_features(ws, corpus_name, N, conds=None):
    import pandas as pd
    ddir = corpus_dir(ws, corpus_name)
    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m.get("rc", 0) == 0]
    if conds:
        ok = [m for m in ok if m["condition"] in conds]
    X = pd.DataFrame([feat(ddir, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = np.array([m["app"] for m in ok])
    cond = np.array([m["condition"] for m in ok])
    ver = np.array([str(m.get("version", "1")) for m in ok])
    return X, y, cond, ver


def cv_fold_scores(X, y, cols):
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    sc, oof = [], np.empty(len(y), dtype=object)
    for tr, te in skf.split(X[cols], y):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X.iloc[tr][cols], y[tr])
        p = m.predict(X.iloc[te][cols])
        oof[te] = p
        sc.append(float(f1_score(y[te], p, average="macro", zero_division=0)))
    return sc, oof


def holm_adjust(raw):
    order = sorted(raw, key=raw.get)
    m = len(order)
    prev = 0.0
    holm = {}
    for i, k in enumerate(order):
        prev = min(1.0, max(prev, (m - i) * raw[k]))
        holm[k] = prev
    return holm


def cell_boot_ci(yt, yp, units, n_boot=2000):
    rng = np.random.default_rng(SEED)
    uniq = sorted(set(units))
    idx_by = {u: [i for i, x in enumerate(units) if x == u] for u in uniq}
    vals = []
    yt_arr = np.asarray(yt)
    yp_arr = np.asarray(yp)
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = [i for u in pick for i in idx_by[u]]
        yy = yt_arr[idx]
        if len(set(yy)) < 2:
            continue
        vals.append(float(f1_score(yy, yp_arr[idx], average="macro", zero_division=0)))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser(description="Supplementary table statistics and permutation null")
    ap.add_argument("--perm", type=int, default=100, help="Number of label permutations (default: 100)")
    ap.add_argument("--ws", default=os.environ.get("QUIC_CT_WS"), help="Corpus workspace root (default: repo root)")
    ap.add_argument("--out", default=None, help="Output JSON path (default: <ws>/results/table_extras.json)")
    args = ap.parse_args()

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ws = os.path.abspath(args.ws) if args.ws else repo
    out_path = os.path.abspath(args.out) if args.out else os.path.join(ws, "results", "table_extras.json")

    # 1. Table 6 ablation at N = 200
    print("== Ablation fold scores at N=200 (controlled) ==", flush=True)
    X, y, cond, ver = load_features(ws, "controlled", 200, CONDS)
    cols_map = {
        "handshake": HS,
        "timing": TM,
        "size": SZ,
        "volume probe": VOL,
        "all early": ALL,
        "candidate robust": ROB,
    }
    scores = {}
    for name, cols in cols_map.items():
        sc, _ = cv_fold_scores(X, y, cols)
        scores[name] = sc
        print(f"  {name:18s} mean={np.mean(sc):.4f} sd={np.std(sc):.4f}", flush=True)

    base = np.array(scores["all early"])
    contrasts = ["handshake", "timing", "size", "candidate robust"]
    raw_p = {k: float(sps.ttest_rel(np.array(scores[k]), base).pvalue)
             for k in scores if k != "all early"}
    holm_p = holm_adjust({k: raw_p[k] for k in contrasts})
    # Also record Holm computed on 4-decimal display-rounded raw p for transparency
    holm_rounded = holm_adjust({k: round(raw_p[k], 4) for k in contrasts})

    ablation = {}
    for k, sc in scores.items():
        arr = np.array(sc)
        ablation[k] = {
            "fold_f1": [round(v, 6) for v in sc],
            "f1": round(float(arr.mean()), 3),
            "std": round(float(arr.std()), 3),
            "f1_exact": float(arr.mean()),
            "std_exact": float(arr.std()),
            "p_raw": raw_p.get(k),
            "p_holm": holm_p.get(k),
            "p_holm_from_4dp_raw": holm_rounded.get(k),
        }

    # 2. Table 12 leave-one-cell-out on v1-only with cell-clustered CI
    print("== Leave-one-cell-out on v1-only (N=200) ==", flush=True)
    m1 = ver == "1"
    X1 = X[m1].reset_index(drop=True)
    y1 = y[m1]
    c1 = cond[m1]
    yt, yp, cell_of = [], [], []
    cells = [(a, cd) for a in sorted(set(y1)) for cd in sorted(set(c1))]
    for app, cd in cells:
        mtr = ~((y1 == app) & (c1 == cd))
        mte = (y1 == app) & (c1 == cd)
        if not mte.any():
            continue
        mm = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X1.loc[mtr, ALL], y1[mtr])
        pred = mm.predict(X1.loc[mte, ALL])
        yt += list(y1[mte])
        yp += list(pred)
        cell_of += [f"{app}|{cd}"] * int(mte.sum())
    loco_pooled = float(f1_score(yt, yp, average="macro", zero_division=0))
    loco_ci = cell_boot_ci(yt, yp, cell_of, n_boot=2000)
    print(f"  v1-only LOCO pooled={loco_pooled:.4f}, cell-clustered CI={loco_ci}", flush=True)
    loco_v1_cell_ci = {
        "pooled": round(loco_pooled, 3),
        "pooled_exact": loco_pooled,
        "ci": loco_ci,
        "n_cells": len(cells),
        "n": int(len(y1)),
    }

    # 3. Permutation null on controlled N=200 under fixed canonical folds
    perm_block = None
    if args.perm > 0:
        print(f"== Label permutation null (n_perm={args.perm}, fixed canonical folds) ==", flush=True)
        X_all = X[ALL].to_numpy()
        folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X_all, y))
        oof_obs = np.empty(len(y), dtype=object)
        for tr, te in folds:
            oof_obs[te] = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X_all[tr], y[tr]).predict(X_all[te])
        obs_pooled = float(f1_score(y, oof_obs, average="macro", zero_division=0))
        obs_foldmean = float(np.mean([f1_score(y[te], oof_obs[te], average="macro", zero_division=0) for _, te in folds]))

        rng = np.random.default_rng(SEED)
        vp, vm = [], []
        for i in range(args.perm):
            yp = rng.permutation(y)
            oof = np.empty(len(y), dtype=object)
            for tr, te in folds:
                oof[te] = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X_all[tr], yp[tr]).predict(X_all[te])
            vp.append(float(f1_score(y, oof, average="macro", zero_division=0)))
            vm.append(float(np.mean([f1_score(y[te], oof[te], average="macro", zero_division=0) for _, te in folds])))
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{args.perm} permutations done", flush=True)
        vp_arr, vm_arr = np.array(vp), np.array(vm)
        perm_block = {
            "n_perm": int(args.perm),
            "observed_pooled": round(obs_pooled, 3),
            "observed_fold_mean": round(obs_foldmean, 3),
            "pooled": {"mean": round(float(vp_arr.mean()), 3), "p95": round(float(np.percentile(vp_arr, 95)), 3),
                       "max": round(float(vp_arr.max()), 3)},
            "fold_mean": {"mean": round(float(vm_arr.mean()), 3), "p95": round(float(np.percentile(vm_arr, 95)), 3),
                          "max": round(float(vm_arr.max()), 3)},
            "protocol": "controlled N=200, 16-feature ALL, RF(300, random_state=0), fixed StratifiedKFold(5, shuffle=True, random_state=0) folds, labels permuted with default_rng(0)",
        }
        print("  fold_mean null:", perm_block["fold_mean"], "| pooled null:", perm_block["pooled"], flush=True)

    out = {
        "ablation_N200": ablation,
        "loco_v1_cell_ci": loco_v1_cell_ci,
        "permutation_controlled_N200": perm_block,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote", out_path)


if __name__ == "__main__":
    main()
