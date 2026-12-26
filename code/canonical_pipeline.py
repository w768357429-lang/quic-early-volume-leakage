#!/usr/bin/env python3
"""Canonical pipeline: one feature implementation, one data loader, one CV.

Writes the main classification metrics to `canonical_results.json` so that the
tables and figures can be generated from a single canonical source.

Feature set (16, matching Section 5.2):
  handshake : version_hdr, dcid_len, scid_len, hs_n_pkts, hs_bytes_up, hs_bytes_dn
  size      : up/sm,ss,smed   dn/sm,ss,smed
  timing    : up/im,is        dn/im,is
`feat()` is copied verbatim from code/analysis_full.py so that the numbers in the
paper come from exactly one implementation.
"""
import json, os, statistics, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(WS, "results", "canonical_results.json")
V2 = 1798521807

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

HS = ["version_hdr", "dcid_len", "scid_len", "hs_n_pkts", "hs_bytes_up", "hs_bytes_dn"]
SZ = ["up_sm", "up_ss", "up_smed", "dn_sm", "dn_ss", "dn_smed"]
TM = ["up_im", "up_is", "dn_im", "dn_is"]
ALL = HS + SZ + TM
VOL = ["n_up", "n_dn", "bytes_up", "bytes_dn"]


# ---- verbatim from code/analysis_full.py ----
def stats(v):
    if not v:
        return [0.0, 0.0, 0.0]
    return [round(statistics.mean(v), 3),
            round(statistics.stdev(v), 3) if len(v) > 1 else 0.0,
            round(statistics.median(v), 3)]


def iat(ts):
    if len(ts) < 2:
        return [0.0, 0.0]
    d = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    return [round(statistics.mean(d), 5), round(statistics.stdev(d), 5) if len(d) > 1 else 0.0]


def quant(v):
    v = sorted(v); n = len(v)
    return [round(v[min(n - 1, int(q * n))], 3) for q in (0.25, 0.5, 0.75, 0.9)] if n else [0.0] * 4


def cv_ts(ts):
    if len(ts) < 3:
        return 0.0
    d = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    m = statistics.mean(d)
    return round(statistics.stdev(d) / m, 4) if m > 0 else 0.0


def feat(ddir, flow_id, N):
    rows = [json.loads(l) for l in open(os.path.join(ddir, "traces", flow_id + ".jsonl"),
                                        encoding="utf-8") if l.strip()]
    up = [r for r in rows if r["dir"] == "up"][:N]
    dn = [r for r in rows if r["dir"] == "dn"][:N]
    hs = [r for r in rows if r.get("long")]
    f = {}
    f["version_hdr"] = 2 if any(r.get("version") == V2 for r in hs) else (1 if any("version" in r for r in hs) else 0)
    f["dcid_len"] = statistics.mode([r["dcid_len"] for r in hs if "dcid_len" in r]) if [r for r in hs if "dcid_len" in r] else 0
    f["scid_len"] = statistics.mode([r["scid_len"] for r in hs if "scid_len" in r]) if [r for r in hs if "scid_len" in r] else 0
    f["hs_n_pkts"] = len(hs)
    f["hs_bytes_up"] = sum(r["size"] for r in hs if r["dir"] == "up")
    f["hs_bytes_dn"] = sum(r["size"] for r in hs if r["dir"] == "dn")
    for k, v in zip(["up_sm", "up_ss", "up_smed"], stats([r["size"] for r in up])):
        f[k] = v
    for k, v in zip(["dn_sm", "dn_ss", "dn_smed"], stats([r["size"] for r in dn])):
        f[k] = v
    for k, v in zip(["up_im", "up_is"], iat([r["t"] for r in up])):
        f[k] = v
    for k, v in zip(["dn_im", "dn_is"], iat([r["t"] for r in dn])):
        f[k] = v
    for k, v in zip(["up_q25", "up_q50", "up_q75", "up_q90"], quant([r["size"] for r in up])):
        f[k] = v
    for k, v in zip(["dn_q25", "dn_q50", "dn_q75", "dn_q90"], quant([r["size"] for r in dn])):
        f[k] = v
    f["up_cv"] = cv_ts([r["t"] for r in up])
    f["dn_cv"] = cv_ts([r["t"] for r in dn])
    # volume block (explicitly reported as a separate feature set)
    f["n_up"], f["n_dn"] = len(up), len(dn)
    f["bytes_up"], f["bytes_dn"] = sum(r["size"] for r in up), sum(r["size"] for r in dn)
    return f


def load(ddir, N, conditions=None):
    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok")]
    if conditions:
        ok = [m for m in ok if m["condition"] in conditions]
    X = pd.DataFrame([feat(ddir, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in ok])
    cond = pd.Series([m["condition"] for m in ok])
    rep = pd.Series([m.get("repeat", 0) for m in ok])
    ver = pd.Series([str(m.get("version", "1")) for m in ok])
    return X, y, cond, rep, ver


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
    fold, oof = [], np.zeros(len(y), dtype=object)
    for tr, te in skf.split(X, y):
        m = make(kind).fit(X.iloc[tr][cols], y.iloc[tr])
        p = m.predict(X.iloc[te][cols])
        oof[te] = p
        fold.append(f1_score(y.iloc[te], p, average="macro", zero_division=0))
    return float(np.mean(fold)), float(np.std(fold)), oof


def main():
    res = {}
    sets = {
        "leaked": (_corpus("data"), ["baseline", "delay", "limited"]),
        "controlled": (_corpus("data_equal"), ["baseline", "delay", "limited"]),
    }
    print("== [T2] N=10, three conditions, four classifiers ==")
    t2 = {}
    for name, (d, conds) in sets.items():
        X, y, *_ = load(d, 10, conds)
        for kind in ("LR", "RF", "LGB"):
            a, s, _ = cv(X, y, ALL, kind)
            b, sb, _ = cv(X, y, VOL, kind)
            t2[f"{name}|{kind}"] = {"full": round(a, 3), "full_std": round(s, 3),
                                    "vol": round(b, 3), "vol_std": round(sb, 3),
                                    "n": len(y)}
            print(f"  {name:11s} {kind:4s} n={len(y):3d} full {a:.3f}±{s:.3f}  vol {b:.3f}±{sb:.3f}")
    res["t2_n10"] = t2

    print("\n== [T4/T5] N=200 controlled: per-class and confusion ==")
    Xc, yc, *_ = load(sets["controlled"][0], 200, sets["controlled"][1])
    a, s, oof = cv(Xc, yc, ALL, "RF")
    labels = sorted(yc.unique())
    prf = precision_recall_fscore_support(yc, oof, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(yc, oof, labels=labels)
    print(f"  in-distribution {a:.3f}±{s:.3f}")
    for i, lab in enumerate(labels):
        print(f"  {lab:12s} P={prf[0][i]:.3f} R={prf[1][i]:.3f} F1={prf[2][i]:.3f}")
    res["t4_perclass"] = {lab: {"P": round(float(prf[0][i]), 3), "R": round(float(prf[1][i]), 3),
                                "F1": round(float(prf[2][i]), 3)} for i, lab in enumerate(labels)}
    res["t5_cm"] = {"labels": labels, "matrix": cm.tolist()}
    res["indist_n200"] = {"f1": round(a, 3), "std": round(s, 3), "n": len(yc)}

    print("\n== [T6] N=200 controlled: feature-family ablation ==")
    abl = {}
    for nm, cols in (("handshake", HS), ("size", SZ), ("timing", TM),
                     ("all early", ALL), ("volume-only", VOL)):
        f1, sd, _ = cv(Xc, yc, cols, "RF")
        abl[nm] = {"f1": round(f1, 3), "std": round(sd, 3)}
        print(f"  {nm:12s} {f1:.3f}±{sd:.3f}")
    res["t6_ablation"] = abl

    print("\n== [T7] N=200 controlled: cross-condition (train baseline) ==")
    Xall, yall, call, *_ = load(sets["controlled"][0], 200, sets["controlled"][1])
    cc = {}
    for tgt in ("delay", "limited"):
        mask_tr = call == "baseline"
        mask_te = call == tgt
        for kind in ("LR", "RF", "LGB"):
            m = make(kind).fit(Xall[mask_tr][ALL], yall[mask_tr])
            p = m.predict(Xall[mask_te][ALL])
            f1 = f1_score(yall[mask_te], p, average="macro", zero_division=0)
            cc[f"baseline->{tgt}|{kind}"] = round(float(f1), 3)
        print(f"  baseline->{tgt:8s} " + " ".join(
            f"{k}={cc[f'baseline->{tgt}|{k}']:.3f}" for k in ("LR", "RF", "LGB")))
    res["t7_cross"] = cc

    print("\n== [T9] N=200 controlled: leave-one-cell-out ==")
    ytrue, ypred = [], []
    per_cell = {}
    for app in sorted(yall.unique()):
        for cd in sorted(call.unique()):
            mtr = ~((yall == app) & (call == cd))
            mte = (yall == app) & (call == cd)
            if not mte.any():
                continue
            m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(Xall[mtr][ALL], yall[mtr])
            p = m.predict(Xall[mte][ALL])
            per_cell[f"{app}|{cd}"] = round(float(f1_score(yall[mte], p, average="macro", zero_division=0)), 3)
            ytrue += list(yall[mte]); ypred += list(p)
    pooled = f1_score(ytrue, ypred, average="macro", zero_division=0)
    print(f"  pooled {pooled:.3f}")
    res["t9_loco"] = {"pooled": round(float(pooled), 3), "per_cell": per_cell}

    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
