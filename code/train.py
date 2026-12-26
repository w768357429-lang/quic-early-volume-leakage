#!/usr/bin/env python3
"""
Train & evaluate (T4): features.csv -> classification results.

Three experiments:
  E1  overall 5-fold stratified CV macro-F1 (LR / RF / LightGBM)
  E2  cross-version generalization (train v1 -> test v2, and reverse)
  E3  cross-condition generalization (train baseline -> test delay/lossy/limited)
"""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, classification_report
import lightgbm as lgb

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.environ.get("DATA_FEATURES", os.path.join(REPO, "data", "features.csv"))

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
        "LightGBM": lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                       num_leaves=31, random_state=0, verbosity=-1),
    }

def main():
    df, X, y = load()
    print(f"dataset: {len(df)} flows, classes={sorted(set(y))}", flush=True)
    print("per-class counts:", dict(y.value_counts()), flush=True)

    # E1: overall CV
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    print("\n[E1] 5-fold macro-F1", flush=True)
    for name, m in models().items():
        s = cross_val_score(m, X, y, cv=cv, scoring="f1_macro", n_jobs=1)
        print(f"  {name:10s} {np.mean(s):.4f} +- {np.std(s):.4f}", flush=True)

    # E2: cross-version
    print("\n[E2] cross-version generalization (macro-F1)", flush=True)
    for src, dst in [("1", "2"), ("2", "1")]:
        tr = df[df.version.astype(str) == src]
        te = df[df.version.astype(str) == dst]
        Xtr = X.loc[tr.index]; ytr = y.loc[tr.index]
        Xte = X.loc[te.index]; yte = y.loc[te.index]
        for name, m in models().items():
            m.fit(Xtr, ytr)
            f = f1_score(yte, m.predict(Xte), average="macro")
            print(f"  train v{src} -> test v{dst}: {name:10s} {f:.4f}", flush=True)

    # E3: cross-condition
    print("\n[E3] cross-condition generalization (train baseline -> test each)", flush=True)
    tr = df[df.condition == "baseline"]
    Xtr, ytr = X.loc[tr.index], y.loc[tr.index]
    for cond in ["delay", "lossy", "limited"]:
        te = df[df.condition == cond]
        if te.empty:
            continue
        Xte, yte = X.loc[te.index], y.loc[te.index]
        for name, m in models().items():
            m.fit(Xtr, ytr)
            f = f1_score(yte, m.predict(Xte), average="macro")
            print(f"  baseline -> {cond:8s}: {name:10s} {f:.4f}", flush=True)

    # E4: EARLY-ONLY features (handshake + first-10-pkt), exclude volume/duration/histogram
    EARLY = ["version_hdr", "dcid_len", "scid_len",
             "n_initial_up", "n_handshake_up", "n_initial_dn", "n_handshake_dn",
             "hs_bytes_up", "hs_bytes_dn", "hs_n_pkts",
             "up_size_mean", "up_size_std", "up_size_med",
             "dn_size_mean", "dn_size_std", "dn_size_med",
             "up_iat_mean", "up_iat_std", "dn_iat_mean", "dn_iat_std"]
    Xe = X[EARLY]
    print("\n[E4] EARLY-ONLY (handshake + first-10-pkt) 5-fold macro-F1", flush=True)
    for name, m in models().items():
        s = cross_val_score(m, Xe, y, cv=cv, scoring="f1_macro", n_jobs=1)
        print(f"  {name:10s} {np.mean(s):.4f} +- {np.std(s):.4f}", flush=True)
    print("[E4b] EARLY-ONLY cross-condition (train baseline -> test each)", flush=True)
    tr = df[df.condition == "baseline"]
    Xtr, ytr = Xe.loc[tr.index], y.loc[tr.index]
    for cond in ["delay", "lossy", "limited"]:
        te = df[df.condition == cond]
        if te.empty:
            continue
        Xte, yte = Xe.loc[te.index], y.loc[te.index]
        for name, m in models().items():
            m.fit(Xtr, ytr)
            f = f1_score(yte, m.predict(Xte), average="macro")
            print(f"  baseline -> {cond:8s}: {name:10s} {f:.4f}", flush=True)

if __name__ == "__main__":
    main()
