import json, os
import numpy as np, pandas as pd

WS = r"C:\Users\76835\Documents\deepseek-harness\default-workspace"
CONDS = ["baseline", "delay", "limited"]
BUDGETS = [10, 20, 50, 100, 200, 500, 1000]

out = {}
for name, d in (("controlled", "data_equal"), ("leaked", "data")):
    root = os.path.join(WS, d)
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

json.dump(out, open(os.path.join(WS, "quic-ct", "canonical_truncation.json"), "w"), indent=2)
print("wrote canonical_truncation.json")
