#!/usr/bin/env python3
"""Grouped / held-out evaluation, so the conservative estimate can be reported.

Computes, with the canonical feature implementation:
  * controlled N=200 : instance 5-fold, repeat-grouped 5-fold (GroupKFold on the
    collection repeat), leave-one-cell-out, and a repeat-grouped bootstrap CI
  * second_impl N=10 : instance 5-fold and repeat-held-out (GroupKFold)
Writes canonical_grouped.json.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL  # noqa: E402

WS = os.environ.get(
    "QUIC_CT_WS",
    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")),
)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "canonical_grouped.json")

def _corpus(name):
    """Resolve a corpus family to a directory that holds manifest.jsonl.

    Accepts either layout:  <WS>/<name>/manifest.jsonl   (author's layout)
    or                      <WS>/data/<name>/manifest.jsonl (shipped layout)
    """
    candidates = [
        os.path.join(WS, name),
        os.path.join(WS, "data", name),
    ]
    alias = {"data_equal": "controlled", "data": "leaked"}
    if name in alias:
        candidates.append(os.path.join(WS, "data", alias[name]))
        candidates.append(os.path.join(WS, alias[name]))
    for c in candidates:
        if os.path.exists(os.path.join(c, "manifest.jsonl")):
            return c
    return candidates[0]


SEED = 0
CONDS = ["baseline", "delay", "limited"]


def load(ddir, N, conds=CONDS, profile=None, use_rc=True):
    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok", True)]
    if use_rc:
        ok = [m for m in ok if m.get("rc", 0) == 0]
    if conds:
        ok = [m for m in ok if m["condition"] in conds]
    if profile:
        ok = [m for m in ok if m.get("profile") == profile]
    X = pd.DataFrame([feat(ddir, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in ok])
    c = pd.Series([m["condition"] for m in ok])
    # some manifests carry no repeat index; the flow_id suffix does (..._07)
    def _rep(m):
        if "repeat" in m:
            return m["repeat"]
        import re as _re
        t = _re.search(r"_(\d+)$", m["flow_id"])
        return int(t.group(1)) if t else 0
    rep = np.array([_rep(m) for m in ok])
    return X, y, c, rep


def cv_stratified(X, y, k=5):
    skf = StratifiedKFold(k, shuffle=True, random_state=SEED)
    sc, oof = [], np.zeros(len(y), dtype=object)
    for tr, te in skf.split(X, y):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X.iloc[tr][ALL], y.iloc[tr])
        p = m.predict(X.iloc[te][ALL])
        oof[te] = p
        sc.append(f1_score(y.iloc[te], p, average="macro", zero_division=0))
    return float(np.mean(sc)), float(np.std(sc)), oof


def cv_grouped(X, y, groups, k=5):
    gkf = GroupKFold(n_splits=k)
    sc, oof = [], np.zeros(len(y), dtype=object)
    for tr, te in gkf.split(X, y, groups):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X.iloc[tr][ALL], y.iloc[tr])
        p = m.predict(X.iloc[te][ALL])
        oof[te] = p
        sc.append(f1_score(y.iloc[te], p, average="macro", zero_division=0))
    return float(np.mean(sc)), float(np.std(sc)), oof


def loco(X, y, c):
    yt, yp = [], []
    for app in sorted(y.unique()):
        for cd in sorted(c.unique()):
            mtr = ~((y == app) & (c == cd)); mte = (y == app) & (c == cd)
            if not mte.any():
                continue
            m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X[mtr][ALL], y[mtr])
            yt += list(y[mte]); yp += list(m.predict(X[mte][ALL]))
    return f1_score(yt, yp, average="macro", zero_division=0)


def grouped_boot(y, pred, groups, n=2000):
    rng = np.random.default_rng(SEED)
    uniq = sorted(set(groups))
    idx_by = {g: [i for i, x in enumerate(groups) if x == g] for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = [i for g in pick for i in idx_by[g]]
        yy = [y[i] for i in idx]
        if len(set(yy)) < 2:
            continue
        vals.append(f1_score(yy, [pred[i] for i in idx], average="macro", zero_division=0))
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]


def main():
    res = {}

    # ---- controlled, N=200 ----
    X, y, c, rep = load(_corpus("data_equal"), 200)
    i_m, i_s, oof = cv_stratified(X, y)
    g_m, g_s, _ = cv_grouped(X, y, rep)
    l_m = loco(X, y, c)
    res["controlled_N200"] = {
        "n": int(len(y)),
        "instance_cv": round(i_m, 3), "instance_std": round(i_s, 3),
        "repeat_grouped_cv": round(g_m, 3), "repeat_grouped_std": round(g_s, 3),
        "leave_one_cell_out": round(float(l_m), 3),
        "grouped_boot_ci_instance": grouped_boot(list(y), list(oof), rep),
        "n_repeat_groups": int(len(set(rep))),
    }
    print("controlled N=200 :", res["controlled_N200"])

    # ---- second implementation, N=10 ----
    d4 = os.environ.get("QUIC_CT_SECOND_IMPL", os.path.join(WS, "data", "second_impl"))
    if not os.path.exists(os.path.join(d4, "manifest.jsonl")):
        d4 = os.path.join(WS, "data", "second_impl")
    Xq, yq, cq, rq = load(d4, 10, conds=None, use_rc=False)
    i_m, i_s, oofq = cv_stratified(Xq, yq)
    g_m, g_s, _ = cv_grouped(Xq, yq, rq)
    res["second_impl_N10"] = {
        "n": int(len(yq)),
        "instance_cv": round(i_m, 3), "instance_std": round(i_s, 3),
        "repeat_grouped_cv": round(g_m, 3), "repeat_grouped_std": round(g_s, 3),
        "grouped_boot_ci_instance": grouped_boot(list(yq), list(oofq), rq),
    }
    print("second impl N=10 :", res["second_impl_N10"])

    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
