#!/usr/bin/env python3
"""Stage B re-analysis for the Computer Networks revision.

Adds, on the fully-crossed v1-only subset:
  1. N=10 leakage table for LR / RF / LightGBM (full vs 4-feature volume-only)
  2. per-class precision/recall/F1 (RF, N=200, controlled)
  3. feature-family ablation (RF, N=200, controlled)
  4. cross-condition transfer: baseline -> delay / limited
  5. leave-one-cell-out over the 12 (app, condition) cells
  6. repeat-grouped bootstrap CIs (resampling units = collection repeats)
  7. lossy condition: baseline -> lossy transfer
"""
import json, os, statistics as st, sys, itertools
from collections import Counter, defaultdict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_recall_fscore_support
import lightgbm as lgb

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


LEAKED = _corpus("data")
CTRL = _corpus("data_equal")
OUT = os.path.join(REPO, "results", "stage_b_results.json")

HS = ["version_hdr", "dcid_len", "scid_len", "hs_n_pkts", "hs_bytes_up", "hs_bytes_dn"]
SZ = ["up_sm", "up_ss", "up_smed", "dn_sm", "dn_ss", "dn_smed"]
TM = ["up_im", "up_is", "dn_im", "dn_is"]
VOL = ["n_up", "n_dn", "bytes_up", "bytes_dn"]
EARLY = HS + SZ + TM
V2 = 1798521807
SEED = 0


def load(manifest_path, traces_dir):
    rows = []
    for line in open(manifest_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        m = json.loads(line)
        if not m.get("ok", True):
            continue
        p = os.path.join(traces_dir, m["flow_id"] + ".jsonl")
        if not os.path.exists(p):
            continue
        rows.append((m, p))
    return rows


def feats(path, N):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        return None
    up = [r for r in rows if r["dir"] == "up"][:N]
    dn = [r for r in rows if r["dir"] == "dn"][:N]
    f = {}
    f["n_up"], f["n_dn"] = len(up), len(dn)
    f["bytes_up"], f["bytes_dn"] = sum(r["size"] for r in up), sum(r["size"] for r in dn)
    ver = next((r["version"] for r in rows if r.get("long") and "version" in r), None)
    f["version_hdr"] = 2 if ver == V2 else (1 if ver is not None else 0)
    lu = [r for r in up if r.get("long")]
    dl = [r["dcid_len"] for r in lu if "dcid_len" in r]
    sl = [r["scid_len"] for r in lu if "scid_len" in r]
    f["dcid_len"] = st.mode(dl) if dl else 0
    f["scid_len"] = st.mode(sl) if sl else 0
    fs = next((i for i, r in enumerate(rows) if not r.get("long")), len(rows))
    hs = rows[:fs]
    f["hs_n_pkts"] = len(hs)
    f["hs_bytes_up"] = sum(r["size"] for r in hs if r["dir"] == "up")
    f["hs_bytes_dn"] = sum(r["size"] for r in hs if r["dir"] == "dn")

    def s3(v):
        return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, st.median(v)) if v else (0.0, 0.0, 0.0)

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


def build(rows, N):
    out = []
    for m, p in rows:
        f = feats(p, N)
        if f is None:
            continue
        f["app"] = m["app"]; f["condition"] = m["condition"]
        f["version"] = str(m.get("version", "1")); f["repeat"] = m.get("repeat", 0)
        out.append(f)
    return out


def make_model(kind):
    if kind == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=SEED))
    if kind == "RF":
        return RandomForestClassifier(n_estimators=300, random_state=SEED)
    if kind == "LGB":
        return lgb.LGBMClassifier(n_estimators=300, random_state=SEED, verbose=-1)
    raise ValueError(kind)


def cv_macro(X, y, kind, k=5):
    k = min(k, min(Counter(y).values()))
    scores = []
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=SEED).split(X, y):
        m = make_model(kind).fit(X[tr], y[tr])
        scores.append(f1_score(y[te], m.predict(X[te]), average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def to_xy(df, cols):
    return np.array([[r[c] for c in cols] for r in df], dtype=float), np.array([r["app"] for r in df])


def grouped_bootstrap(y, pred, groups, n=1000, seed=0):
    """Resample whole collection repeats (groups), not individual flows."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    idx_by_g = defaultdict(list)
    for i, g in enumerate(groups):
        idx_by_g[g].append(i)
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = [i for g in pick for i in idx_by_g[g]]
        yy = [y[i] for i in idx]
        if len(set(yy)) < 2:
            continue
        vals.append(f1_score(yy, [pred[i] for i in idx], average="macro", zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    leaked_rows = load(os.path.join(LEAKED, "manifest.jsonl"), os.path.join(LEAKED, "traces"))
    ctrl_rows = load(os.path.join(CTRL, "manifest.jsonl"), os.path.join(CTRL, "traces"))
    print("loaded:", len(leaked_rows), "leaked,", len(ctrl_rows), "controlled")

    res = {}

    # ---------- v1-only balanced subsets ----------
    L1 = [r for r in leaked_rows if str(r[0].get("version")) == "1"]
    C1 = [r for r in ctrl_rows if str(r[0].get("version")) == "1"]
    print("v1-only:", len(L1), "leaked,", len(C1), "controlled")
    print("  leaked cells :", dict(Counter((m["app"], m["condition"]) for m, _ in L1)))
    print("  controlled cells:", dict(Counter((m["app"], m["condition"]) for m, _ in C1)))

    dL10, dC10 = build(L1, 10), build(C1, 10)
    dL200, dC200 = build(L1, 200), build(C1, 200)

    # 1) N=10 leakage table
    print("\n== [1] N=10 on v1-only: full vs volume-only ==")
    tab1 = {}
    for name, df in (("leaked", dL10), ("controlled", dC10)):
        for kind in ("LR", "RF", "LGB"):
            Xf, y = to_xy(df, EARLY); Xv, _ = to_xy(df, VOL)
            af, sf = cv_macro(Xf, y, kind)
            av, sv = cv_macro(Xv, y, kind)
            tab1[f"{name}|{kind}"] = {"full": round(af, 3), "full_std": round(sf, 3),
                                      "vol": round(av, 3), "vol_std": round(sv, 3)}
            print(f"  {name:11s} {kind:4s} full {af:.3f}±{sf:.3f}   volume-only {av:.3f}±{sv:.3f}")
    res["n10_v1only"] = tab1

    # 2) per-class (RF, controlled, N=200)
    print("\n== [2] per-class P/R/F1, RF, N=200, controlled (v1-only) ==")
    X, y = to_xy(dC200, EARLY)
    k = 5
    oof = np.empty(len(y), dtype=object)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=SEED).split(X, y):
        m = make_model("RF").fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
    labels = sorted(set(y))
    prf = precision_recall_fscore_support(y, oof, labels=labels, average=None, zero_division=0)
    for i, lab in enumerate(labels):
        print(f"  {lab:12s} P={prf[0][i]:.3f} R={prf[1][i]:.3f} F1={prf[2][i]:.3f}")
    res["perclass_v1only"] = {lab: {"P": round(float(prf[0][i]), 3),
                                    "R": round(float(prf[1][i]), 3),
                                    "F1": round(float(prf[2][i]), 3)}
                              for i, lab in enumerate(labels)}
    res["macro_f1_oof_v1only"] = round(float(f1_score(y, oof, average="macro", zero_division=0)), 3)

    # 3) ablation (RF, controlled, N=200)
    print("\n== [3] ablation, RF, N=200, controlled (v1-only) ==")
    abl = {}
    for name, cols in (("handshake", HS), ("size", SZ), ("timing", TM),
                       ("all early", EARLY), ("volume-only", VOL)):
        a, s = cv_macro(to_xy(dC200, cols)[0], y, "RF")
        abl[name] = {"f1": round(a, 3), "std": round(s, 3)}
        print(f"  {name:12s} {a:.3f}±{s:.3f}")
    res["ablation_v1only"] = abl

    # 4) cross-condition (train baseline -> test delay / limited)
    print("\n== [4] cross-condition, RF, N=200 (v1-only) ==")
    cc = {}
    for tgt in ("delay", "limited"):
        tr = [r for r in dC200 if r["condition"] == "baseline"]
        te = [r for r in dC200 if r["condition"] == tgt]
        Xtr, ytr = to_xy(tr, EARLY); Xte, yte = to_xy(te, EARLY)
        m = make_model("RF").fit(Xtr, ytr)
        pred = m.predict(Xte)
        f1 = f1_score(yte, pred, average="macro", zero_division=0)
        lo, hi = grouped_bootstrap(list(yte), list(pred), [r["repeat"] for r in te])
        cc[f"baseline->{tgt}"] = {"f1": round(float(f1), 3), "ci": [round(lo, 3), round(hi, 3)],
                                  "n_train": len(ytr), "n_test": len(yte)}
        print(f"  baseline->{tgt:8s} F1={f1:.3f}  grouped-boot CI [{lo:.3f},{hi:.3f}]")
    res["cross_condition_v1only"] = cc

    # 5) leave-one-cell-out over (app, condition)
    print("\n== [5] leave-one-cell-out, RF, N=200, controlled (v1-only) ==")
    cells = sorted({(r["app"], r["condition"]) for r in dC200})
    ytrue, ypred, grp = [], [], []
    per_cell = {}
    for cell in cells:
        tr = [r for r in dC200 if (r["app"], r["condition"]) != cell]
        te = [r for r in dC200 if (r["app"], r["condition"]) == cell]
        if not te:
            continue
        Xtr, ytr = to_xy(tr, EARLY); Xte, yte = to_xy(te, EARLY)
        m = make_model("RF").fit(Xtr, ytr)
        pred = m.predict(Xte)
        sc = f1_score(yte, pred, average="macro", zero_division=0)
        per_cell[f"{cell[0]}|{cell[1]}"] = round(float(sc), 3)
        ytrue += list(yte); ypred += list(pred); grp += [r["repeat"] for r in te]
    pooled = f1_score(ytrue, ypred, average="macro", zero_division=0)
    lo, hi = grouped_bootstrap(ytrue, ypred, grp)
    print(f"  pooled = {pooled:.3f}  grouped-boot CI [{lo:.3f},{hi:.3f}]")
    print("  per cell:", per_cell)
    res["leave_one_cell_out_v1only"] = {"pooled": round(float(pooled), 3),
                                        "ci": [round(lo, 3), round(hi, 3)],
                                        "per_cell": per_cell}

    # 6) grouped bootstrap for the main in-distribution number
    print("\n== [6] in-distribution grouped-bootstrap CI, RF, N=200 (v1-only) ==")
    lo, hi = grouped_bootstrap(list(y), list(oof), [r["repeat"] for r in dC200])
    print(f"  in-distribution {res['macro_f1_oof_v1only']:.3f}  CI [{lo:.3f},{hi:.3f}]")
    res["in_dist_ci_v1only"] = {"f1": res["macro_f1_oof_v1only"], "ci": [round(lo, 3), round(hi, 3)]}

    # 7) lossy condition on the leaked family
    print("\n== [7] lossy transfer on the leaked family (v1-only, RF, N=200) ==")
    dL200_all = dL200
    tr = [r for r in dL200_all if r["condition"] == "baseline"]
    out7 = {}
    for tgt in ("delay", "limited", "lossy"):
        te = [r for r in dL200_all if r["condition"] == tgt]
        if not te:
            continue
        Xtr, ytr = to_xy(tr, EARLY); Xte, yte = to_xy(te, EARLY)
        m = make_model("RF").fit(Xtr, ytr)
        pred = m.predict(Xte)
        f1 = f1_score(yte, pred, average="macro", zero_division=0)
        lo, hi = grouped_bootstrap(list(yte), list(pred), [r["repeat"] for r in te])
        out7[f"baseline->{tgt}"] = {"f1": round(float(f1), 3), "ci": [round(lo, 3), round(hi, 3)]}
        print(f"  baseline->{tgt:8s} F1={f1:.3f}  CI [{lo:.3f},{hi:.3f}]")
    res["lossy_transfer_v1only"] = out7

    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
