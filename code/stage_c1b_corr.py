#!/usr/bin/env python3
"""Stage C1b: which features carry the volume signal?

Rank the 16 early features by |Spearman correlation| with log(early volume) on
the leaked family, then retrain the classifier on

  * all 16 features                       (reference)
  * the 4 most volume-correlated features (the suspected carrier)
  * the 4 least volume-correlated features (the residual hypothesis)

A classifier that still reaches its full accuracy on the least correlated subset
would mean the volume signal is not in those features; one that collapses on
that subset and survives on the most correlated subset localises the leak.
"""
import json, os, statistics as st
import numpy as np
from scipy.stats import spearmanr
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


OUT = os.path.join(REPO, "results", "stage_c1b_results.json")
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


def load(d, N):
    rows = []
    for line in open(os.path.join(d, "manifest.jsonl"), encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        m = json.loads(line)
        if not m.get("ok", True) or m.get("condition") not in CONDS:
            continue
        p = os.path.join(d, "traces", m["flow_id"] + ".jsonl")
        if not os.path.exists(p):
            continue
        f = feats(p, N)
        if f is None:
            continue
        f["y"] = m["app"]
        rows.append(f)
    return rows


def cv(rows, cols, k=5):
    X = np.array([[r[c] for c in cols] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows])
    sc = []
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=SEED).split(X, y):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X[tr], y[tr])
        sc.append(f1_score(y[te], m.predict(X[te]), average="macro", zero_division=0))
    return float(np.mean(sc)), float(np.std(sc))


def main():
    res = {}
    for name, d in (("leaked", _corpus("data")), ("controlled", _corpus("data_equal"))):
        rows = load(d, 10)
        z = np.log1p(np.array([r["bytes_up"] + r["bytes_dn"] for r in rows], float))
        cors = {}
        for c in EARLY:
            v = np.array([r[c] for r in rows], float)
            if np.std(v) == 0:
                cors[c] = 0.0
            else:
                cors[c] = float(spearmanr(v, z).statistic)
        ranked = sorted(cors.items(), key=lambda kv: -abs(kv[1]))
        top4 = [c for c, _ in ranked[:4]]
        bot4 = [c for c, _ in ranked[-4:]]
        a_all, s_all = cv(rows, EARLY)
        a_top, s_top = cv(rows, top4)
        a_bot, s_bot = cv(rows, bot4)
        res[name] = {
            "n": len(rows),
            "spearman_with_volume": {k: round(v, 3) for k, v in ranked},
            "all16": round(a_all, 3), "top4": round(a_top, 3), "bottom4": round(a_bot, 3),
            "top4_features": top4, "bottom4_features": bot4,
        }
        print(f"\n== {name} (N=10, n={len(rows)}) ==")
        print("  |rho| ranking:", ", ".join(f"{c}={v:+.2f}" for c, v in ranked))
        print(f"  all 16      : {a_all:.3f} +- {s_all:.3f}")
        print(f"  top4   {top4} : {a_top:.3f} +- {s_top:.3f}")
        print(f"  bottom4 {bot4} : {a_bot:.3f} +- {s_bot:.3f}")
    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
