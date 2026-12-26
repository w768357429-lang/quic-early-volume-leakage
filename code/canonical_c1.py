#!/usr/bin/env python3
"""Volume residualization and volume-correlation feature ablation (canonical features)."""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from canonical_pipeline import feat, ALL, VOL, HS, SZ, TM  # noqa: E402

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(WS, "results", "canonical_c1.json")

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


def load(ddir, N):
    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in CONDS]
    X = pd.DataFrame([feat(ddir, m["flow_id"], N) for m in ok]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = pd.Series([m["app"] for m in ok])
    z = np.log1p(X["bytes_up"].values + X["bytes_dn"].values)
    return X, y, z


def residualize(Xtr, Xte, ztr, zte):
    Rtr, Rte = np.empty_like(Xtr), np.empty_like(Xte)
    A = np.column_stack([np.ones_like(ztr), ztr])
    Ate = np.column_stack([np.ones_like(zte), zte])
    for j in range(Xtr.shape[1]):
        beta, *_ = np.linalg.lstsq(A, Xtr[:, j], rcond=None)
        Rtr[:, j] = Xtr[:, j] - A @ beta
        Rte[:, j] = Xte[:, j] - Ate @ beta
    return Rtr, Rte


def run(X, y, cols, mode, seed=SEED, k=5):
    A = X[cols].values
    skf = StratifiedKFold(k, shuffle=True, random_state=seed)
    rng = np.random.default_rng(seed)
    sc = []
    for tr, te in skf.split(A, y):
        if mode == "baseline":
            Xtr, Xte = A[tr], A[te]
        else:
            z = np.log1p(X["bytes_up"].values + X["bytes_dn"].values)
            ztr = z[tr].copy()
            if mode == "placebo":
                ztr = rng.permutation(ztr)
            Xtr, Xte = residualize(A[tr], A[te], ztr, z[te])
        m = RandomForestClassifier(n_estimators=300, random_state=seed).fit(Xtr, y[tr])
        sc.append(f1_score(y[te], m.predict(Xte), average="macro", zero_division=0))
    return float(np.mean(sc)), float(np.std(sc))


def main():
    res = {}
    for name, d in (("leaked", _corpus("data")),
                    ("controlled", _corpus("data_equal"))):
        X, y, z = load(d, 10)
        # C1b: correlation ranking
        cors = {}
        for c in ALL:
            v = X[c].values.astype(float)
            cors[c] = 0.0 if np.std(v) == 0 else float(spearmanr(v, z).statistic)
        ranked = sorted(cors.items(), key=lambda kv: -abs(kv[1]))
        top4 = [c for c, _ in ranked[:4]]
        bot4 = [c for c, _ in ranked[-4:]]
        a_all, s_all = run(X, y, ALL, "baseline")
        a_top, s_top = run(X, y, top4, "baseline")
        a_bot, s_bot = run(X, y, bot4, "baseline")
        a_res, s_res = run(X, y, ALL, "residualized")
        a_pl, s_pl = run(X, y, ALL, "placebo")
        res[name] = {
            "n": int(len(y)),
            "spearman": {k: round(v, 3) for k, v in ranked},
            "top4": top4, "bottom4": bot4,
            "all16": round(a_all, 3), "top4_f1": round(a_top, 3), "bot4_f1": round(a_bot, 3),
            "residualized": round(a_res, 3), "placebo": round(a_pl, 3),
        }
        print(f"\n== {name} (N=10, n={len(y)}) ==")
        print("  ranking:", ", ".join(f"{c}={v:+.2f}" for c, v in ranked[:6]), "...")
        print(f"  all16 {a_all:.3f}  top4 {a_top:.3f} {top4}  bot4 {a_bot:.3f}")
        print(f"  residualized {a_res:.3f}  placebo {a_pl:.3f}")
    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
