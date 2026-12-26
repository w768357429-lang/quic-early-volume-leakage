#!/usr/bin/env python3
"""Canonical recompute of manuscript Tables 7, 8, 11 and 12.

Output keys in canonical_tables.json (kept for backward compatibility) map to
PDF tables as follows:
  t7  -> PDF Table 7  : classifiers x {in-distribution, baseline->delay, baseline->limited}
  t8  -> PDF Table 8  : per-class F1, trained on baseline, tested on baseline / delay / limited
  t10 -> PDF Table 11 : second implementation (aioquic vs quic-go), full vs volume-only at N = 10
  t11 -> PDF Table 12 : balanced v1-only subset metrics (rows 1-4 and v1 reference values)
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_recall_fscore_support

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL, HS, SZ, TM, VOL  # noqa: E402

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(WS, "results", "canonical_tables.json")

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
ROB = HS + ["up_q25", "up_q50", "up_q75", "up_q90",
            "dn_q25", "dn_q50", "dn_q75", "dn_q90", "up_cv", "dn_cv"]


def load(ddir, N, conds=None, profile=None):
    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok", True) and m.get("rc", 0) == 0]
    if conds:
        ok = [m for m in ok if m["condition"] in conds]
    if profile:
        ok = [m for m in ok if m.get("profile") == profile]
    X = pd.DataFrame([feat(ddir, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in ok])
    cond = pd.Series([m["condition"] for m in ok])
    ver = pd.Series([str(m.get("version", "1")) for m in ok])
    return X, y, cond, ver


def make(kind):
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=SEED))
    if kind == "RF":
        return RandomForestClassifier(n_estimators=300, random_state=SEED)
    if kind == "LGB":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=300, random_state=SEED, verbose=-1)
    raise ValueError(kind)


def cv(X, y, cols, kind="RF", k=5):
    skf = StratifiedKFold(k, shuffle=True, random_state=SEED)
    sc, oof = [], np.zeros(len(y), dtype=object)
    for tr, te in skf.split(X[cols], y):
        m = make(kind).fit(X.iloc[tr][cols], y.iloc[tr])
        p = m.predict(X.iloc[te][cols])
        oof[te] = p
        sc.append(f1_score(y.iloc[te], p, average="macro", zero_division=0))
    return float(np.mean(sc)), float(np.std(sc)), oof


def cross(X, y, cond, cols, tgt, kind="RF"):
    tr = cond == "baseline"
    te = cond == tgt
    m = make(kind).fit(X[tr][cols], y[tr])
    p = m.predict(X[te][cols])
    return float(f1_score(y[te], p, average="macro", zero_division=0)), list(y[te]), list(p)


def main():
    res = {}
    d, de = _corpus("data"), _corpus("data_equal")

    # ---------- Table 7 ----------
    print("== T7: classifiers x settings, N=200 controlled ==")
    X, y, cond, _ = load(de, 200, CONDS)
    t7 = {}
    for kind in ("LR", "RF", "LGB"):
        a, s, _ = cv(X, y, ALL, kind)
        b, _, _ = cross(X, y, cond, ALL, "delay", kind)
        c, _, _ = cross(X, y, cond, ALL, "limited", kind)
        t7[kind] = {"indist": round(a, 3), "delay": round(b, 3), "limited": round(c, 3)}
        print(f"  {kind:4s} indist {a:.3f}  delay {b:.3f}  limited {c:.3f}")
    a, s, _ = cv(X, y, ROB, "RF")
    b, _, _ = cross(X, y, cond, ROB, "delay")
    c, _, _ = cross(X, y, cond, ROB, "limited")
    t7["R"] = {"indist": round(a, 3), "delay": round(b, 3), "limited": round(c, 3)}
    print(f"  R    indist {a:.3f}  delay {b:.3f}  limited {c:.3f}")
    cnn = json.load(open(os.path.join(WS, "results", "canonical_cnn.json")))
    t7["CNN"] = {"indist": cnn["controlled_N200"]["f1"],
                 "delay": cnn["cnn_baseline_to_delay"], "limited": cnn["cnn_baseline_to_limited"]}
    res["t7"] = t7

    # ---------- Table 8 ----------
    print("\n== T8: per-class F1, trained on baseline ==")
    Xb, yb = X[cond == "baseline"], y[cond == "baseline"]
    _, _, oof_b = cv(Xb.reset_index(drop=True), yb.reset_index(drop=True), ALL, "RF")
    labels = sorted(set(y))
    rows = {}
    prf = precision_recall_fscore_support(yb.reset_index(drop=True), oof_b, labels=labels, average=None, zero_division=0)
    rows["baseline"] = {lab: round(float(prf[2][i]), 3) for i, lab in enumerate(labels)}
    for tgt in ("delay", "limited"):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(Xb[ALL], yb)
        te = cond == tgt
        p = m.predict(X[te][ALL])
        pr = precision_recall_fscore_support(y[te], p, labels=labels, average=None, zero_division=0)
        rows[tgt] = {lab: round(float(pr[2][i]), 3) for i, lab in enumerate(labels)}
    for lab in labels:
        print(f"  {lab:12s} base {rows['baseline'][lab]:.3f}  delay {rows['delay'][lab]:.3f}  limited {rows['limited'][lab]:.3f}")
    res["t8"] = rows

    # ---------- PDF Table 11 (JSON key t10) ----------
    print("\n== T11 (JSON key t10): aioquic vs quic-go, N=10 ==")
    t10 = {}
    # aioquic (first stack) values are taken from canonical_results.json (Table 2, RF row)
    cr = json.load(open(os.path.join(WS, "results", "canonical_results.json")))
    t10["aioquic_conf"] = {"full": cr["t2_n10"]["leaked|RF"]["full"],
                           "vol": cr["t2_n10"]["leaked|RF"]["vol"]}
    t10["aioquic_eq"] = {"full": cr["t2_n10"]["controlled|RF"]["full"],
                         "vol": cr["t2_n10"]["controlled|RF"]["vol"]}
    d4 = os.environ.get("QUIC_CT_SECOND_IMPL",
                       os.path.join(WS, "data", "second_impl"))
    for prof, key in (("original", "quicgo_conf"), ("equal", "quicgo_eq")):
        Xq, yq, cq, _ = load(d4, 10, None, profile=prof)
        a, s, _ = cv(Xq, yq, ALL, "RF")
        v, sv, _ = cv(Xq, yq, VOL, "RF")
        t10[key] = {"full": round(a, 3), "full_std": round(s, 3),
                    "vol": round(v, 3), "vol_std": round(sv, 3), "n": int(len(yq))}
        print(f"  quic-go {prof:9s} n={len(yq):3d} full {a:.3f}±{s:.3f}  vol {v:.3f}±{sv:.3f}")
    res["t10"] = t10

    # ---------- PDF Table 12 (JSON key t11) ----------
    print("\n== T12 (JSON key t11): balanced v1-only subset ==")
    t11 = {}
    # N=10 rows
    for name, ddir, lab in (("leaked", d, "leaked"), ("controlled", de, "controlled")):
        Xa, ya, ca, va = load(ddir, 10, CONDS)
        m = va == "1"
        X1, y1 = Xa[m].reset_index(drop=True), ya[m].reset_index(drop=True)
        f1f, _, _ = cv(X1, y1, ALL, "RF")
        f1v, _, _ = cv(X1, y1, VOL, "RF")
        t11[f"{lab}_n10"] = {"full_v1": round(f1f, 3), "vol_v1": round(f1v, 3), "n": int(len(y1))}
        print(f"  {lab:11s} N=10 v1 n={len(y1):3d}  full {f1f:.3f}  vol {f1v:.3f}")
    # N=200 rows on v1-only controlled
    Xc, yc, cc, vc = load(de, 200, CONDS)
    m1 = vc == "1"
    X1 = Xc[m1].reset_index(drop=True); y1 = yc[m1].reset_index(drop=True); c1 = cc[m1].reset_index(drop=True)
    f1i, _, oof1 = cv(X1, y1, ALL, "RF")
    # leave one cell out on v1
    yt, yp = [], []
    for app in sorted(y1.unique()):
        for cd in sorted(c1.unique()):
            mtr = ~((y1 == app) & (c1 == cd)); mte = (y1 == app) & (c1 == cd)
            if not mte.any():
                continue
            mm = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X1[mtr][ALL], y1[mtr])
            yt += list(y1[mte]); yp += list(mm.predict(X1[mte][ALL]))
    loco = f1_score(yt, yp, average="macro", zero_division=0)
    dl, _, _ = cross(X1, y1, c1, ALL, "delay")
    t11["controlled_n200"] = {"indist_v1": round(f1i, 3), "loco_v1": round(float(loco), 3),
                              "delay_v1": round(dl, 3), "n": int(len(y1))}
    print(f"  controlled N=200 v1 n={len(y1):3d} indist {f1i:.3f}  loco {loco:.3f}  delay {dl:.3f}")
    res["t11"] = t11

    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
