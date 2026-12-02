import json, os, sys
import numpy as np, pandas as pd

WS = os.environ.get("QUIC_CT_WS", r"C:\Users\76835\Documents\deepseek-harness\default-workspace")
CONDS = ["baseline", "delay", "limited"]

print("total bytes per flow and per class (controlled family, full flow):")
for name, d in (("controlled", "data_equal"), ("leaked", "data")):
    root = os.path.join(WS, d)
    man = [json.loads(l) for l in open(os.path.join(root, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    ok = [m for m in man if m.get("ok") and m["condition"] in CONDS]
    rows = []
    for m in ok:
        p = os.path.join(root, "traces", m["flow_id"] + ".jsonl")
        if not os.path.exists(p):
            continue
        tot = 0
        for line in open(p, encoding="utf-8"):
            if line.strip():
                tot += json.loads(line)["size"]
        rows.append((m["app"], tot))
    df = pd.DataFrame(rows, columns=["app", "bytes"])
    g = df.groupby("app")["bytes"].agg(["count", "mean", "std", "min", "max"])
    print(f"\n{name}:")
    for app, r in g.iterrows():
        print(f"  {app:12s} n={int(r['count']):3d} mean={r['mean']/1048576:.3f} MiB "
              f"({r['mean']:.0f} B)  min={r['min']/1048576:.3f}  max={r['max']/1048576:.3f} MiB")
    print(f"  overall mean {df['bytes'].mean():.0f} B = {df['bytes'].mean()/1048576:.3f} MiB")
