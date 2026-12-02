#!/usr/bin/env python3
"""leakage_audit.py -- one-command volume-leakage audit for early QUIC classifiers.

Given a directory that contains `manifest.jsonl` and `traces/`, this script
reports the two numbers the paper argues about:

  * macro-F1 of the early-feature classifier at observation budget N
  * macro-F1 of a four-feature volume-only baseline at the same budget

If the baseline matches the classifier, the early accuracy is available from
transfer volume alone. Run it on a volume-confounded dataset and on a
volume-equalized dataset; the difference is the leakage gap of Eq. (1).

Usage
-----
  python leakage_audit.py --data ../data              # leaked family
  python leakage_audit.py --data ../data_equal        # volume-equalized
  python leakage_audit.py --data ../data --N 200 --grouped

Options
  --N        observation budget in datagrams per direction (default 10)
  --grouped  also report a bootstrap CI that resamples collection repeats
'  --json     print the result as JSON
  --conditions  restrict to a subset, e.g. baseline,delay,limited

The numbers may differ from the manuscript tables in the second decimal: the
manuscript uses the pipeline in code/analysis_full.py, while this script is a
compact re-implementation meant for auditing other datasets.
"""'
import argparse, json, os, statistics as st, sys

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

HS = ["version_hdr", "dcid_len", "scid_len", "hs_n_pkts", "hs_bytes_up", "hs_bytes_dn"]
SZ = ["up_sm", "up_ss", "up_smed", "dn_sm", "dn_ss", "dn_smed"]
TM = ["up_im", "up_is", "dn_im", "dn_is"]
VOL = ["n_up", "n_dn", "bytes_up", "bytes_dn"]
EARLY = HS + SZ + TM
V2 = 1798521807
SEED = 0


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

    first_short = next((i for i, r in enumerate(rows) if not r.get("long")), len(rows))
    hs = rows[:first_short]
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


def load(data_dir, N, conditions=None):
    rows, groups = [], []
    man = os.path.join(data_dir, "manifest.jsonl")
    for line in open(man, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        m = json.loads(line)
        if not m.get("ok", True):
            continue
        if conditions and m.get("condition") not in conditions:
            continue
        p = os.path.join(data_dir, "traces", m["flow_id"] + ".jsonl")
        if not os.path.exists(p):
            continue
        f = feats(p, N)
        if f is None:
            continue
        f["y"] = m["app"]
        rows.append(f)
        groups.append(m.get("repeat", 0))
    return rows, groups


def cv(rows, cols, k=5):
    X = np.array([[r[c] for c in cols] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows])
    k = min(k, min(int((y == lab).sum()) for lab in set(y)))
    scores, oof = [], np.empty(len(y), dtype=object)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=SEED).split(X, y):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED).fit(X[tr], y[tr])
        pred = m.predict(X[te])
        oof[te] = pred
        scores.append(f1_score(y[te], pred, average="macro", zero_division=0))
    return float(np.mean(scores)), float(np.std(scores)), list(y), list(oof)


def grouped_ci(y, pred, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    uniq = sorted(set(groups))
    by_g = {g: [i for i, x in enumerate(groups) if x == g] for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = [i for g in pick for i in by_g[g]]
        yy = [y[i] for i in idx]
        if len(set(yy)) < 2:
            continue
        vals.append(f1_score(yy, [pred[i] for i in idx], average="macro", zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory with manifest.jsonl and traces/")
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--grouped", action="store_true")
    ap.add_argument("--conditions", default="", help="comma-separated condition filter, e.g. baseline,delay,limited")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    conds = [c.strip() for c in args.conditions.split(",") if c.strip()] or None
    rows, groups = load(args.data, args.N, conds)
    if not rows:
        sys.exit("no usable flows found in " + args.data)

    f_full, s_full, y, oof = cv(rows, EARLY)
    f_vol, s_vol, _, _ = cv(rows, VOL)

    out = {
        "data": os.path.abspath(args.data),
        "N": args.N,
        "flows": len(rows),
        "classes": sorted({r["y"] for r in rows}),
        "full_macro_f1": round(f_full, 3),
        "full_std": round(s_full, 3),
        "volume_only_macro_f1": round(f_vol, 3),
        "volume_only_std": round(s_vol, 3),
        "gap": round(f_full - f_vol, 3),
        "chance": round(1.0 / len({r["y"] for r in rows}), 3),
    }
    if args.grouped:
        lo, hi = grouped_ci(y, oof, groups)
        out["full_grouped_ci"] = [round(lo, 3), round(hi, 3)]

    if args.json:
        print(json.dumps(out, indent=2))
        return

    print(f"data            : {out['data']}")
    print(f"budget N        : {out['N']} datagrams per direction")
    print(f"flows           : {out['flows']}  classes={out['classes']}  chance={out['chance']}")
    print(f"full features   : {out['full_macro_f1']:.3f} +- {out['full_std']:.3f}", end="")
    if args.grouped:
        print(f"  grouped 95% CI {out['full_grouped_ci']}")
    else:
        print()
    print(f"volume-only (4) : {out['volume_only_macro_f1']:.3f} +- {out['volume_only_std']:.3f}")
    print(f"gap             : {out['gap']:+.3f}")
    verdict = ("volume-only baseline reproduces the classifier -> early accuracy is volume leakage"
               if abs(out["gap"]) <= 0.05 else
               "volume-only baseline does not explain the classifier")
    print(f"reading         : {verdict}")


if __name__ == "__main__":
    main()
