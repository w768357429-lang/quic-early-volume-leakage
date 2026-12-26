import json, os, sys
import numpy as np, pandas as pd


WS = os.environ.get("QUIC_CT_WS", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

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

print("total bytes per flow and per class (controlled family, full flow):")
for name, d in (("controlled", _corpus("data_equal")), ("leaked", _corpus("data"))):
    root = d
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
