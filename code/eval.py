#!/usr/bin/env python3
"""
Full evaluation (T4): features.csv -> results.
Experiments:
  E1  overall CV macro-F1 (full features)
  E4  early-only CV (handshake + first-10-pkt)
  E4c early-only cross-version
  E5  feature drift analysis (per-condition mean shift vs baseline)
  E6  robust early-only (drop raw timing, keep size quantiles + CV) CV + cross-condition
  E7  leave-one-condition-out (train on 3 conditions, test held-out)
"""
import numpy as np, pandas as pd, sys
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import lightgbm as lgb

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_DDIR = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DATA_DIR", os.path.join(_REPO, "data"))
DATA = _DDIR + r"\features.csv"

EARLY = ["version_hdr", "dcid_len", "scid_len",
         "n_initial_up", "n_handshake_up", "n_initial_dn", "n_handshake_dn",
         "hs_bytes_up", "hs_bytes_dn", "hs_n_pkts",
         "up_size_mean", "up_size_std", "up_size_med",
         "dn_size_mean", "dn_size_std", "dn_size_med",
         "up_iat_mean", "up_iat_std", "dn_iat_mean", "dn_iat_std"]
ROBUST = ["version_hdr", "dcid_len", "scid_len",
          "n_initial_up", "n_handshake_up", "n_initial_dn", "n_handshake_dn",
          "hs_bytes_up", "hs_bytes_dn", "hs_n_pkts",
          "up_q25", "up_q50", "up_q75", "up_q90",
          "dn_q25", "dn_q50", "dn_q75", "dn_q90",
          "up_iat_cv", "dn_iat_cv"]

def load():
    df = pd.read_csv(DATA)
    drop = ["flow_id", "app", "version", "condition"]
    X = df.drop(columns=drop).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = df["app"].astype(str)
    return df, X, y

def models():
    return {
        "LR": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "RF": RandomForestClassifier(n_estimators=300, random_state=0),
        "LightGBM": lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03,
                                       num_leaves=15, max_depth=4,
                                       min_child_samples=20, reg_lambda=1.0,
                                       reg_alpha=0.1, random_state=0, verbosity=-1),
    }

def cv_macro(model, X, y):
    s = cross_val_score(model, X, y,
                        cv=StratifiedKFold(5, shuffle=True, random_state=0),
                        scoring="f1_macro", n_jobs=1)
    return np.mean(s), np.std(s)

def main():
    df, X, y = load()
    cv5 = StratifiedKFold(5, shuffle=True, random_state=0)
    print(f"dataset: {len(df)} flows, classes={sorted(set(y))}", flush=True)

    print("\n[E1] FULL features 5-fold macro-F1", flush=True)
    for n, m in models().items():
        mu, sd = cv_macro(m, X, y); print(f"  {n:9s} {mu:.4f} +- {sd:.4f}", flush=True)

    print("\n[E4] EARLY-only 5-fold macro-F1", flush=True)
    Xe = X[EARLY]
    for n, m in models().items():
        mu, sd = cv_macro(m, Xe, y); print(f"  {n:9s} {mu:.4f} +- {sd:.4f}", flush=True)

    print("\n[E4c] EARLY-only cross-version", flush=True)
    for src, dst in [("1", "2"), ("2", "1")]:
        tr = df[df.version.astype(str) == src]; te = df[df.version.astype(str) == dst]
        for n, m in models().items():
            m.fit(Xe.loc[tr.index], y.loc[tr.index])
            f = f1_score(y.loc[te.index], m.predict(Xe.loc[te.index]), average="macro")
            print(f"  v{src}->v{dst}: {n:9s} {f:.4f}", flush=True)

    print("\n[E5] feature drift (|mean_cond - mean_base| / std_base), top shifted early features", flush=True)
    base = df[df.condition == "baseline"]
    shifts = []
    for col in EARLY:
        mb, sb = X.loc[base.index, col].mean(), X.loc[base.index, col].std() or 1.0
        for cond in ["delay", "lossy", "limited"]:
            c = df[df.condition == cond]
            mc = X.loc[c.index, col].mean()
            shifts.append((col, cond, round(abs(mc - mb) / sb, 2)))
    shifts.sort(key=lambda t: -t[2])
    for col, cond, s in shifts[:12]:
        print(f"  {col:16s} {cond:8s} shift={s}", flush=True)

    print("\n[E6] ROBUST early-only (size quantiles + CV, no raw timing) 5-fold macro-F1", flush=True)
    Xr = X[ROBUST]
    for n, m in models().items():
        mu, sd = cv_macro(m, Xr, y); print(f"  {n:9s} {mu:.4f} +- {sd:.4f}", flush=True)
    print("[E6b] ROBUST early-only cross-condition (train baseline -> test each)", flush=True)
    tr = df[df.condition == "baseline"]
    for cond in ["delay", "lossy", "limited"]:
        te = df[df.condition == cond]
        for n, m in models().items():
            m.fit(Xr.loc[tr.index], y.loc[tr.index])
            f = f1_score(y.loc[te.index], m.predict(Xr.loc[te.index]), average="macro")
            print(f"  baseline->{cond:8s}: {n:9s} {f:.4f}", flush=True)

    print("\n[E7] leave-one-condition-out (train 3, test held-out) — early-only, RF/LightGBM", flush=True)
    conds = ["baseline", "delay", "lossy", "limited"]
    for held in conds:
        tr = df[df.condition != held]; te = df[df.condition == held]
        for n in ["RF", "LightGBM"]:
            m = models()[n]
            m.fit(Xe.loc[tr.index], y.loc[tr.index])
            f = f1_score(y.loc[te.index], m.predict(Xe.loc[te.index]), average="macro")
            print(f"  held={held:8s}: {n:9s} {f:.4f}", flush=True)

if __name__ == "__main__":
    main()
