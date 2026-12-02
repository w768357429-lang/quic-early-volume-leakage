#!/usr/bin/env python3
"""
Feature extraction (T3): traces/*.jsonl + manifest.jsonl -> features.csv

Protocol-aware, passive-only features (no decryption):
  - version (normalized 1|2), dcid_len / scid_len (mode)
  - handshake region = datagrams before the first 1-RTT (short-header) packet:
        handshake bytes up/dn, Initial/Handshake packet counts (type bits differ v1/v2)
  - early timing: first 10 datagrams size & inter-arrival stats (up / dn)
  - size histogram (8 bins) over all datagrams, up/down byte ratio, totals, duration
Label = application class (from manifest).
"""
import csv, json, os, statistics, sys

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(BASE), "data")

SIZE_BINS = [0, 40, 80, 160, 320, 640, 1200, 1500, 2000, 10**9]
V2 = 1798521807  # RFC 9369 version 2

def hist(sizes):
    n = len(SIZE_BINS) - 1
    out = [0] * n
    for s in sizes:
        for i in range(n):
            if SIZE_BINS[i] <= s < SIZE_BINS[i + 1]:
                out[i] += 1
                break
    tot = sum(out) or 1
    return [round(x / tot, 4) for x in out]

def stats(vals):
    if not vals:
        return [0.0, 0.0, 0.0]
    return [round(statistics.mean(vals), 3),
            round(statistics.stdev(vals), 3) if len(vals) > 1 else 0.0,
            round(statistics.median(vals), 3)]

def iat(times):
    if len(times) < 2:
        return [0.0, 0.0]
    d = [times[i + 1] - times[i] for i in range(len(times) - 1)]
    return [round(statistics.mean(d), 5),
            round(statistics.stdev(d), 5) if len(d) > 1 else 0.0]

def extract(flow_id):
    path = os.path.join(DATA, "traces", flow_id + ".jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if not rows:
        return None
    f = {}
    up = [r for r in rows if r["dir"] == "up"]
    dn = [r for r in rows if r["dir"] == "dn"]
    f["n_up"], f["n_dn"] = len(up), len(dn)
    f["bytes_up"], f["bytes_dn"] = sum(r["size"] for r in up), sum(r["size"] for r in dn)
    f["ratio"] = round(f["bytes_up"] / (f["bytes_dn"] or 1), 4)
    f["duration"] = round(rows[-1]["t"] - rows[0]["t"], 5)

    # version: normalized to 1|2
    ver = next((r["version"] for r in rows if r.get("long") and "version" in r), None)
    f["version_hdr"] = 2 if ver == V2 else (1 if ver is not None else 0)

    long_up = [r for r in up if r.get("long")]
    f["dcid_len"] = statistics.mode([r["dcid_len"] for r in long_up if "dcid_len" in r]) if [r for r in long_up if "dcid_len" in r] else 0
    f["scid_len"] = statistics.mode([r["scid_len"] for r in long_up if "scid_len" in r]) if [r for r in long_up if "scid_len" in r] else 0

    # handshake region = before first short-header (1-RTT) datagram
    first_short = next((i for i, r in enumerate(rows) if not r.get("long")), len(rows))
    hs = rows[:first_short]
    hs_up = [r for r in hs if r["dir"] == "up"]
    hs_dn = [r for r in hs if r["dir"] == "dn"]
    # type bits: v1 Initial=0,Handshake=2 ; v2 Initial=1,Handshake=3
    init = {0, 1}; hsk = {2, 3}
    f["n_initial_up"] = sum(1 for r in hs_up if r.get("pkt_type") in init)
    f["n_handshake_up"] = sum(1 for r in hs_up if r.get("pkt_type") in hsk)
    f["n_initial_dn"] = sum(1 for r in hs_dn if r.get("pkt_type") in init)
    f["n_handshake_dn"] = sum(1 for r in hs_dn if r.get("pkt_type") in hsk)
    f["hs_bytes_up"] = sum(r["size"] for r in hs_up)
    f["hs_bytes_dn"] = sum(r["size"] for r in hs_dn)
    f["hs_n_pkts"] = len(hs)

    # early (first 10 datagrams per direction)
    e_up, e_dn = up[:10], dn[:10]
    for k, v in zip(["up_size_mean", "up_size_std", "up_size_med"], stats([r["size"] for r in e_up])): f[k] = v
    for k, v in zip(["dn_size_mean", "dn_size_std", "dn_size_med"], stats([r["size"] for r in e_dn])): f[k] = v
    for k, v in zip(["up_iat_mean", "up_iat_std"], iat([r["t"] for r in e_up])): f[k] = v
    for k, v in zip(["dn_iat_mean", "dn_iat_std"], iat([r["t"] for r in e_dn])): f[k] = v
    # robust / drift-invariant features
    def quantiles(vals):
        v = sorted(vals)
        n = len(v)
        if not n:
            return [0.0, 0.0, 0.0, 0.0]
        return [round(v[min(n-1, int(q*n))], 3) for q in (0.25, 0.5, 0.75, 0.9)]
    for k, v in zip(["up_q25", "up_q50", "up_q75", "up_q90"], quantiles([r["size"] for r in e_up])): f[k] = v
    for k, v in zip(["dn_q25", "dn_q50", "dn_q75", "dn_q90"], quantiles([r["size"] for r in e_dn])): f[k] = v
    def cv(times):
        if len(times) < 3:
            return 0.0
        d = [times[i+1] - times[i] for i in range(len(times)-1)]
        m = statistics.mean(d)
        return round(statistics.stdev(d) / m, 4) if m > 0 else 0.0
    f["up_iat_cv"] = cv([r["t"] for r in e_up])
    f["dn_iat_cv"] = cv([r["t"] for r in e_dn])
    for i, x in enumerate(hist([r["size"] for r in rows])):
        f[f"hist{i}"] = x
    return f

FIELDS = ["flow_id", "app", "version", "condition",
          "n_up", "n_dn", "bytes_up", "bytes_dn", "ratio", "duration",
          "version_hdr", "dcid_len", "scid_len",
          "n_initial_up", "n_handshake_up", "n_initial_dn", "n_handshake_dn",
          "hs_bytes_up", "hs_bytes_dn", "hs_n_pkts",
          "up_size_mean", "up_size_std", "up_size_med",
          "dn_size_mean", "dn_size_std", "dn_size_med",
          "up_iat_mean", "up_iat_std", "dn_iat_mean", "dn_iat_std",
          "up_q25", "up_q50", "up_q75", "up_q90",
          "dn_q25", "dn_q50", "dn_q75", "dn_q90",
          "up_iat_cv", "dn_iat_cv",
          "hist0", "hist1", "hist2", "hist3", "hist4", "hist5", "hist6", "hist7"]

def main():
    manifest = [json.loads(l) for l in open(os.path.join(DATA, "manifest.jsonl"), encoding="utf-8") if l.strip()]
    out = []
    for m in manifest:
        if not m.get("ok"):
            continue
        f = extract(m["flow_id"])
        if f is None:
            continue
        f.update(flow_id=m["flow_id"], app=m["app"], version=m["version"], condition=m["condition"])
        out.append(f)
    with open(os.path.join(DATA, "features.csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=FIELDS)
        w.writeheader()
        for f in out:
            w.writerow({k: f.get(k, "") for k in FIELDS})
    print(f"features.csv written: {len(out)} rows", flush=True)

if __name__ == "__main__":
    main()
