#!/usr/bin/env python3
"""Canonical 1D-CNN baseline, seeded and parameterised by budget N.

Same architecture as code/cnn_baseline.py (2x Conv1d+ReLU+MaxPool -> FC64 -> FC4,
log1p packet sizes, zero-padded to N), but with torch.manual_seed(SEED) before
every fold so the numbers are reproducible.

Reports:
  N=10  leaked / controlled        -> Table 2 CNN row
  N=200 controlled                 -> in-distribution and cross-condition CNN comparison
"""
import json, os, sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score

WS = os.environ.get("QUIC_CT_WS",
                    os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
OUT = os.path.join(WS, "results", "canonical_cnn.json")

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


def build_seqs(ddir, flow_id, N):
    rows = [json.loads(l) for l in open(os.path.join(ddir, "traces", flow_id + ".jsonl"),
                                        encoding="utf-8") if l.strip()]
    up = [r["size"] for r in rows if r["dir"] == "up"][:N]
    dn = [r["size"] for r in rows if r["dir"] == "dn"][:N]
    a = np.zeros(N, dtype=np.float32)
    b = np.zeros(N, dtype=np.float32)
    a[:len(up)] = np.log1p(up)
    b[:len(dn)] = np.log1p(dn)
    return np.stack([a, b], axis=0)


def make_cnn(N, n_cls):
    return nn.Sequential(
        nn.Conv1d(2, 32, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(32, 64, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Flatten(), nn.Linear(64 * (N // 4), 64), nn.ReLU(), nn.Linear(64, n_cls))


def train_eval(X, y, tr, te, N, n_cls, epochs=30):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = make_cnn(N, n_cls)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    lossf = nn.CrossEntropyLoss()
    ds = TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y[tr]))
    dl = DataLoader(ds, batch_size=32, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            lossf(model(xb), yb).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X[te])).argmax(1).numpy()
    return f1_score(y[te], pred, average="macro", zero_division=0)


def load(ddir, N, conds):
    man = [json.loads(l) for l in open(os.path.join(ddir, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in conds]
    classes = sorted({m["app"] for m in ok})
    cls = {c: i for i, c in enumerate(classes)}
    X = np.stack([build_seqs(ddir, m["flow_id"], N) for m in ok]).astype(np.float32)
    y = np.array([cls[m["app"]] for m in ok])
    cond = np.array([m["condition"] for m in ok])
    rep = np.array([m.get("repeat", 0) for m in ok])
    return X, y, cond, len(classes), classes, rep


def main():
    res = {}
    for name, d in (("leaked", _corpus("data")),
                    ("controlled", _corpus("data_equal"))):
        for N in (10, 200):
            X, y, cond, n_cls, classes, rep = load(d, N, CONDS)
            skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
            sc = [train_eval(X, y, tr, te, N, n_cls) for tr, te in skf.split(X, y)]
            print(f"{name:11s} N={N:<4d} n={len(y):3d}  in-dist {np.mean(sc):.3f}+-{np.std(sc):.3f}")
            res[f"{name}_N{N}"] = {"n": len(y), "f1": round(float(np.mean(sc)), 3),
                                   "std": round(float(np.std(sc)), 3)}
            if name == "controlled" and N == 200:
                for c in ("delay", "limited"):
                    tr = np.where(cond == "baseline")[0]
                    te = np.where(cond == c)[0]
                    f = train_eval(X, y, tr, te, N, n_cls)
                    print(f"    baseline->{c:8s} {f:.3f}")
                    res[f"cnn_baseline_to_{c}"] = round(float(f), 3)
    json.dump(res, open(OUT, "w"), indent=2)
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
