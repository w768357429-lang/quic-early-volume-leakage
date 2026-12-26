#!/usr/bin/env python3
"""All ordered condition pairs (PDF Table 10): no adaptation, per-domain
standardisation and CORAL. Canonical features, consistent with Tables 2, 7 and 8."""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL  # noqa: E402
from canonical_adapt import coral, sqrtm  # noqa: E402

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(WS, "results", "canonical_adapt_pairs.json")
SEED = 0
CONDS = ["baseline", "delay", "limited"]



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


def load(ddir, N):
    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in CONDS]
    X = pd.DataFrame([feat(ddir, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in ok])
    c = pd.Series([m["condition"] for m in ok])
    return X, y, c


def rf():
    return RandomForestClassifier(n_estimators=300, random_state=SEED)


def main():
    X, y, c = load(_corpus("data_equal"), 200)
    # in-distribution reference for each condition (5-fold)
    indist = {}
    for cond in CONDS:
        m = c == cond
        Xi, yi = X[m].reset_index(drop=True), y[m].reset_index(drop=True)
        sc = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xi, yi):
            sc.append(f1_score(yi[te], rf().fit(Xi.iloc[tr], yi[tr]).predict(Xi.iloc[te]),
                               average="macro", zero_division=0))
        indist[cond] = round(float(np.mean(sc)), 3)
        print(f"in-distribution {cond:10s} {indist[cond]:.3f}")

    res = {"indist": indist, "pairs": {}}
    print("\ndirection                 no-adapt  per-domain-std  CORAL")
    for src in CONDS:
        for tgt in CONDS:
            if src == tgt:
                continue
            ms, mt = c == src, c == tgt
            Xs, ys = X[ms][ALL].values, y[ms].values
            Xt, yt = X[mt][ALL].values, y[mt].values

            a = f1_score(yt, rf().fit(Xs, ys).predict(Xt), average="macro", zero_division=0)

            m_s, s_s = Xs.mean(0), Xs.std(0) + 1e-9
            m_t, s_t = Xt.mean(0), Xt.std(0) + 1e-9
            b = f1_score(yt, rf().fit((Xs - m_s) / s_s, ys).predict((Xt - m_t) / s_t),
                         average="macro", zero_division=0)

            cc = f1_score(yt, rf().fit(coral(Xs, Xt), ys).predict(Xt), average="macro", zero_division=0)

            key = f"{src}->{tgt}"
            res["pairs"][key] = {"no_adapt": round(float(a), 3),
                                 "per_domain_std": round(float(b), 3),
                                 "coral": round(float(cc), 3),
                                 "in_dist": indist[tgt]}
            print(f"{key:24s}  {a:.3f}      {b:.3f}         {cc:.3f}")

    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
