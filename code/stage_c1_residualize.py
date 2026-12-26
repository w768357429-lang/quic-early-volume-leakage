#!/usr/bin/env python3
"""Stage C1: volume residualization as a train-time intervention.

For every early feature we fit (on the training folds only) a linear model
against the observed early volume

    z = log(1 + bytes_up + bytes_dn within the first N datagrams per direction)

and replace the feature by its residual. The residual is what remains once the
linear volume component is removed, so a classifier trained on residuals cannot
read the volume proxy through those features. Two controls are included:

  * baseline       : plain RF on the 16 early features
  * residualized   : RF on volume residuals
  * placebo        : RF on residuals against a *permuted* volume variable, which
                     measures how much accuracy the procedure costs by itself

If residualized accuracy on the volume-confounded family falls to the level of
the volume-equalized family, the early accuracy was carried by volume.
"""
import json, os, statistics as st
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

WS = REPO
CORPUS = os.environ.get("QUIC_CT_WS")   # optional: author's corpus root
if CORPUS:
    WS = CORPUS

def _corpus(name):
    """Resolve a corpus family to the directory holding manifest.jsonl."""
    alias = {"data_equal": "controlled", "data": "leaked"}
    candidates = [os.path.join(WS, name), os.path.join(WS, "data", name)]
    if name in alias:
        candidates.append(os.path.join(WS, "data", alias[name]))
        candidates.append(os.path.join(WS, alias[name]))
    for c in candidates:
        if os.path.exists(os.path.join(c, "manifest.jsonl")):
            return c
    return candidates[0]


OUT = os.path.join(REPO, "results", "stage_c1_results.json")
HS = ["version_hdr", "dcid_len", "scid_len", "hs_n_pkts", "hs_bytes_up", "hs_bytes_dn"]
SZ = ["up_sm", "up_ss", "up_smed", "dn_sm", "dn_ss", "dn_smed"]
TM = ["up_im", "up_is", "dn_im", "dn_is"]
EARLY = HS + SZ + TM
V2 = 1798521807
SEED = 0
CONDS = ("baseline", "delay", "limited")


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


def load(data_dir, N):
    rows = []
    for line in open(os.path.join(data_dir, "manifest.jsonl"), encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        m = json.loads(line)
        if not m.get("ok", True) or m.get("condition") not in CONDS:
            continue
        p = os.path.join(data_dir, "traces", m["flow_id"] + ".jsonl")
        if not os.path.exists(p):
            continue
        f = feats(p, N)
        if f is None:
            continue
        f["y"] = m["app"]
        rows.append(f)
    return rows


def matrix(rows, cols):
    return np.array([[r[c] for c in cols] for r in rows], dtype=float)


def zvol(rows):
    return np.log1p(np.array([r["bytes_up"] + r["bytes_dn"] for r in rows], dtype=float))


def residualize(X_tr, X_te, z_tr, z_te):
    """Per-column linear regression on z, fitted on training rows only."""
    R_tr = np.empty_like(X_tr)
    R_te = np.empty_like(X_te)
    A = np.column_stack([np.ones_like(z_tr), z_tr])
    A_te = np.column_stack([np.ones_like(z_te), z_te])
    for j in range(X_tr.shape[1]):
        beta, *_ = np.linalg.lstsq(A, X_tr[:, j], rcond=None)
        R_tr[:, j] = X_tr[:, j] - A @ beta
        R_te[:, j] = X_te[:, j] - A_te @ beta
    return R_tr, R_te


def run(rows, mode, k=5, seed=SEED):
    y = np.array([r["y"] for r in rows])
    X = matrix(rows, EARLY)
    z = zvol(rows)
    rng = np.random.default_rng(seed)
    scores = []
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        if mode == "baseline":
            Xtr, Xte = X[tr], X[te]
        else:
            ztr = z[tr].copy()
            if mode == "placebo":
                ztr = rng.permutation(ztr)     # permuted only inside the training folds
            Xtr, Xte = residualize(X[tr], X[te], ztr, z[te])
        m = RandomForestClassifier(n_estimators=300, random_state=seed).fit(Xtr, y[tr])
        scores.append(f1_score(y[te], m.predict(Xte), average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    res = {}
    for name, d in (("leaked", _corpus("data")), ("controlled", _corpus("data_equal"))):
        for N in (10, 200):
            rows = load(_corpus(d), N)
            line = {}
            for mode in ("baseline", "residualized", "placebo"):
                a, s = run(rows, mode)
                line[mode] = {"f1": round(a, 3), "std": round(s, 3)}
            res[f"{name}_N{N}"] = {"n": len(rows), **line}
            b = line["baseline"]["f1"]; r = line["residualized"]["f1"]; p = line["placebo"]["f1"]
            print(f"{name:11s} N={N:<4d} n={len(rows):3d}  "
                  f"baseline {b:.3f}  residualized {r:.3f}  placebo {p:.3f}  "
                  f"(drop {b - r:+.3f}, procedure cost {b - p:+.3f})")
    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
