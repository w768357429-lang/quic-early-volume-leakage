#!/usr/bin/env python3
"""All ordered condition pairs (P2): no adaptation, per-domain standardisation,
CORAL. Canonical features, so the numbers join Tables 2/7/8."""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, r"C:\Users\76835\Documents\deepseek-harness\default-workspace\quic-ct")
from canonical_pipeline import feat, ALL  # noqa: E402
from canonical_adapt import coral, sqrtm  # noqa: E402

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(WS, "quic-ct", "canonical_adapt_pairs.json")
SEED = 0
CONDS = ["baseline", "delay", "limited"]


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
    X, y, c = load(os.path.join(WS, "data_equal"), 200)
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
