import json, os
import numpy as np, pandas as pd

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


CONDS = ["baseline", "delay", "limited"]
BUDGETS = [10, 20, 50, 100, 200, 500, 1000]

out = {}
for name, d in (("controlled", _corpus("data_equal")), ("leaked", _corpus("data"))):
    root = d
    man = [json.loads(l) for l in open(os.path.join(root, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in CONDS]
    recs = []
    for m in ok:
        p = os.path.join(root, "traces", m["flow_id"] + ".jsonl")
        if not os.path.exists(p):
            continue
        up = dn = 0
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                up += r["dir"] == "up"
                dn += r["dir"] == "dn"
        recs.append((m["app"], min(up, dn)))
    df = pd.DataFrame(recs, columns=["app", "short"])
    rows = []
    for N in BUDGETS:
        truncated = int((df.short < N).sum())
        rows.append({"N": N, "truncated": truncated, "n": int(len(df)),
                     "pct": round(100 * truncated / len(df), 1)})
        print(f"{name:11s} N={N:<5d} {truncated:3d}/{len(df)} ({100*truncated/len(df):4.1f}%)")
    out[name] = rows
    # the smallest N at which nothing is truncated
    safe = [N for N in BUDGETS if (df.short < N).sum() == 0]
    print(f"  -> fully filled for N <= {max(safe) if safe else 'none'}\n")

json.dump(out, open(os.path.join(REPO, "results", "canonical_truncation.json"), "w"), indent=2)
print("wrote canonical_truncation.json")
