#!/usr/bin/env python3
"""Export all 13 manuscript tables to CSV from committed JSON results.

Pure Python standard library -- runs in about one second without numpy, pandas
or scikit-learn, and without unpacking traces. Every exported number is read
from the result JSONs under results/ (or computed arithmetically from them,
e.g. differences full - probe).

Usage:
    python code/export_manuscript_tables.py
    python code/export_manuscript_tables.py --results-dir results --out-dir results/tables
"""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_json(results_dir, name):
    path = os.path.join(results_dir, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Required result file not found: {path}\n"
            f"If this is perclass_ci.json, canonical_lossy.json or table_extras.json, "
            f"generate them with code/perclass_ci.py, code/canonical_lossy.py and "
            f"code/compute_table_extras.py (or run run_all.sh / run_all.ps1).")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def f2_halfup(x):
    return str(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def signed3(x):
    s = f"{x:+.3f}"
    return s.replace("-0.000", "0.000")


def signed2(x):
    s = f"{x:+.2f}"
    return s.replace("-0.00", "0.00")


def write_csv(out_dir, filename, header, rows):
    path = os.path.join(out_dir, filename)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow(r)
    return path


def main():
    ap = argparse.ArgumentParser(description="Export manuscript Tables 1-13 to CSV from results JSONs")
    ap.add_argument("--results-dir", default=os.path.join(REPO, "results"))
    ap.add_argument("--out-dir", default=None, help="Output directory (default: <results-dir>/tables)")
    args = ap.parse_args()
    rd = os.path.abspath(args.results_dir)
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(rd, "tables")
    os.makedirs(out_dir, exist_ok=True)

    trunc = load_json(rd, "canonical_truncation.json")
    cr = load_json(rd, "canonical_results.json")
    cnn = load_json(rd, "canonical_cnn.json")
    fill = load_json(rd, "canonical_fillable.json")
    pci = load_json(rd, "perclass_ci.json")
    ct = load_json(rd, "canonical_tables.json")
    tex = load_json(rd, "table_extras.json")
    adapt = load_json(rd, "canonical_adapt.json")
    apairs = load_json(rd, "canonical_adapt_pairs.json")
    cci = load_json(rd, "canonical_ci.json")
    sess = load_json(rd, "canonical_sessions.json")
    cross = load_json(rd, "canonical_crossbatch.json")
    vshift = load_json(rd, "canonical_volume_shift.json")

    csv_paths = []

    def emit(filename, cols, rows):
        p = write_csv(out_dir, filename, cols, [[r[c] for c in cols] for r in rows])
        csv_paths.append(p)

    # Table 1
    tmap = {r["N"]: r for r in trunc["controlled"]}
    lmap = {r["N"]: r for r in trunc["leaked"]}
    rows = []
    for n in [10, 20, 50, 100, 200, 500, 1000]:
        def pct_str(p):
            return f"{int(round(p))}%" if abs(p - round(p)) < 1e-9 else f"{p:.1f}%"
        rows.append({"Budget N": str(n), "controlled": pct_str(tmap[n]["pct"]), "leaked": pct_str(lmap[n]["pct"])})
    emit("table01_truncation.csv", ["Budget N", "controlled", "leaked"], rows)

    # Table 2
    rows = []
    for label, kind in (("LR", "LR"), ("RF", "RF"), ("LightGBM", "LGB")):
        lk = cr["t2_n10"][f"leaked|{kind}"]
        ct_ = cr["t2_n10"][f"controlled|{kind}"]
        rows.append({"Model": label, "leaked": f"{f3(lk['full'])} ± {f3(lk['full_std'])}",
                     "controlled": f"{f3(ct_['full'])} ± {f3(ct_['full_std'])}",
                     "gap": f2(round(lk["full"] - ct_["full"], 2))})
    lk, ct_ = cnn["leaked_N10"], cnn["controlled_N10"]
    rows.append({"Model": "CNN", "leaked": f"{f3(lk['f1'])} ± {f3(lk['std'])}",
                 "controlled": f"{f3(ct_['f1'])} ± {f3(ct_['std'])}",
                 "gap": f2(round(lk["f1"] - ct_["f1"], 2))})
    emit("table02_leaked_vs_controlled_n10.csv", ["Model", "leaked", "controlled", "gap"], rows)

    # Table 3
    src3 = {(fam, r["N"]): r for fam in ("controlled", "leaked") for r in fill["probe_table"][fam]}
    rows = []
    for fam in ("controlled", "leaked"):
        for n in ([10, 20, 50, 100, 200, 500] if fam == "controlled" else [10, 20]):
            r = src3[(fam, n)]
            rows.append({"Family": fam, "N": str(n), "full": f3(r["full"]), "probe": f3(r["probe"]), "gap": signed3(r["gap"])})
    emit("table03_fillable_budgets.csv", ["Family", "N", "full", "probe", "gap"], rows)

    # Table 4
    order4 = ["web", "interactive", "video", "bulk"]
    rows = []
    for cls in order4:
        d = pci["per_class"][cls]
        def fmt_ci(mkey, ckey):
            lo, hi = d[ckey]
            return f"{f3(d[mkey])} [{f2(round(lo, 3))}, {f2(round(hi, 3))}]"
        rows.append({"Class": cls, "Precision": fmt_ci("P", "P_ci"), "Recall": fmt_ci("R", "R_ci"),
                     "F1": fmt_ci("F1", "F1_ci")})
    emit("table04_per_class_prf1_ci.csv", ["Class", "Precision", "Recall", "F1"], rows)

    # Table 5
    labels = cr["t5_cm"]["labels"]
    mat = cr["t5_cm"]["matrix"]
    hdr5 = ["true \\ predicted", "web", "int.", "video", "bulk"]
    rows = []
    for cls in order4:
        ri = labels.index(cls)
        vals = [mat[ri][labels.index(c2)] for c2 in order4]
        rows.append({"true \\ predicted": cls, "web": vals[0], "int.": vals[1], "video": vals[2], "bulk": vals[3]})
    emit("table05_confusion_matrix.csv", hdr5, rows)

    # Table 6
    abl = cr["t6_ablation"]
    ex_abl = tex["ablation_N200"]
    t6_order = [
        ("handshake only", abl["handshake"], ex_abl["handshake"]),
        ("timing only", abl["timing"], ex_abl["timing"]),
        ("size only", abl["size"], ex_abl["size"]),
        ("volume probe", abl["volume-only"], ex_abl["volume probe"]),
        ("all early", abl["all early"], None),
        ("candidate robust", ex_abl["candidate robust"], ex_abl["candidate robust"]),
    ]
    rows = []
    for label, pt_src, p_src in t6_order:
        f1v = pt_src["f1"]
        sdv = pt_src.get("std", pt_src.get("sd"))
        p_raw = p_src["p_raw"] if p_src is not None else None
        p_holm = p_src["p_holm"] if p_src is not None else None
        rows.append({"Feature set": label, "Macro-F1": f"{f3(f1v)} ± {f3(sdv)}",
                     "p (raw)": float(f"{p_raw:.6g}") if p_raw is not None else "",
                     "p (Holm)": float(f"{p_holm:.6g}") if p_holm is not None else ""})
    emit("table06_ablation.csv", ["Feature set", "Macro-F1", "p (raw)", "p (Holm)"], rows)

    # Table 7
    t7 = ct["t7"]
    label7 = {"indist": "in-distribution", "delay": "baseline -> delay", "limited": "baseline -> limited"}
    rows = []
    for key in ("indist", "delay", "limited"):
        rows.append({"Setting": label7[key], "LR": f3(t7["LR"][key]), "RF": f3(t7["RF"][key]),
                     "LGB": f3(t7["LGB"][key]), "CNN": f3(t7["CNN"][key]), "R (RF)": f3(t7["R"][key])})
    emit("table07_cross_condition_models.csv", ["Setting", "LR", "RF", "LGB", "CNN", "R (RF)"], rows)

    # Table 8
    t8 = ct["t8"]
    rows = []
    for cls in order4:
        rows.append({"Class": cls, "baseline (5-fold)": f3(t8["baseline"][cls]),
                     "30 ms delay": f3(t8["delay"][cls]), "10 Mbps": f3(t8["limited"][cls])})
    emit("table08_per_class_cross_condition.csv", ["Class", "baseline (5-fold)", "30 ms delay", "10 Mbps"], rows)

    # Table 9
    base9 = adapt["no_adaptation"]
    t9_spec = [
        ("no adaptation", "no_adaptation"),
        ("per-domain standardization", "ttn_corrected"),
        ("CORAL covariance alignment", "coral"),
        ("size-only feature subset", "size_only"),
        ("training with the limited condition added", "plus_limited"),
    ]
    rows = []
    for label, key in t9_spec:
        chg = "-" if key == "no_adaptation" else signed3(round(adapt[key] - base9, 3))
        rows.append({"Variant": label, "F1": f3(adapt[key]), "Change": chg})
    emit("table09_adaptation_variants.csv", ["Variant", "F1", "Change"], rows)

    # Table 10
    pairs = apairs["pairs"]
    t10_order = [
        ("baseline -> delay", "baseline->delay"),
        ("baseline -> limited", "baseline->limited"),
        ("delay -> baseline", "delay->baseline"),
        ("delay -> limited", "delay->limited"),
        ("limited -> delay", "limited->delay"),
        ("limited -> baseline", "limited->baseline"),
    ]
    rows = []
    for label, key in t10_order:
        r = pairs[key]
        rows.append({"Direction": label, "none": f3(r["no_adapt"]), "marginal": f3(r["per_domain_std"]),
                     "CORAL": f3(r["coral"]), "in-dist": f3(r["in_dist"])})
    emit("table10_ordered_condition_pairs.csv", ["Direction", "none", "marginal", "CORAL", "in-dist"], rows)

    # Table 11
    t10k = ct["t10"]
    t11_spec = [
        ("aioquic (echo)", "confounded", "aioquic_conf"),
        ("aioquic (echo)", "equalized", "aioquic_eq"),
        ("quic-go (HTTP/3)", "confounded", "quicgo_conf"),
        ("quic-go (HTTP/3)", "equalized", "quicgo_eq"),
    ]
    rows = []
    for impl, vc, key in t11_spec:
        r = t10k[key]
        rows.append({"Implementation": impl, "Volume condition": vc, "Full": f3(r["full"]),
                     "Volume-only": f3(r["vol"]), "Gap": signed3(round(r["full"] - r["vol"], 3))})
    emit("table11_second_implementation.csv", ["Implementation", "Volume condition", "Full", "Volume-only", "Gap"], rows)

    # Table 12
    t11k = ct["t11"]
    t2n = cr["t2_n10"]
    loco_v1 = tex["loco_v1_cell_ci"]
    loco_full = fill["loco_cell_ci"]
    rows = [
        {"Setting": "leaked, full features (N = 10)", "v1-only": f3(t11k["leaked_n10"]["full_v1"]),
         "full set": f3(t2n["leaked|RF"]["full"])},
        {"Setting": "leaked, volume-only (N = 10)", "v1-only": f3(t11k["leaked_n10"]["vol_v1"]),
         "full set": f3(t2n["leaked|RF"]["vol"])},
        {"Setting": "controlled, full features (N = 10)", "v1-only": f3(t11k["controlled_n10"]["full_v1"]),
         "full set": f3(t2n["controlled|RF"]["full"])},
        {"Setting": "controlled, volume-only (N = 10)", "v1-only": f3(t11k["controlled_n10"]["vol_v1"]),
         "full set": f3(t2n["controlled|RF"]["vol"])},
        {"Setting": "controlled, in-distribution (N = 200)",
         "v1-only": f"{f3(cci['indist']['f1'])} [{f3(cci['indist']['ci'][0])}, {f3(cci['indist']['ci'][1])}]",
         "full set": f3(t7["RF"]["indist"])},
        {"Setting": "leave one cell out (N = 200)",
         "v1-only": f"{f3(loco_v1['pooled'])} [{f2(loco_v1['ci'][0])}, {f2(loco_v1['ci'][1])}]",
         "full set": f"{f3(loco_full['pooled'])} [{f2(loco_full['ci'][0])}, {f2(loco_full['ci'][1])}]"},
    ]
    emit("table12_balanced_v1_subset.csv", ["Setting", "v1-only", "full set"], rows)

    # Table 13
    b12 = cross["batch1->batch2"]
    b21 = cross["batch2->batch1"]
    rows = [
        {"Split": "batch 2, in-session CV", "detail": "-", "full": f3(sess["batch2"]["indist_full"]), "probe": f3(sess["batch2"]["indist_probe"])},
        {"Split": "batch 3, in-session CV", "detail": "-", "full": f3(sess["batch3"]["indist_full"]), "probe": f3(sess["batch3"]["indist_probe"])},
        {"Split": "batch 2 -> batch 3", "detail": "same host", "full": f3(sess["batch2->batch3"]["full"]), "probe": f3(sess["batch2->batch3"]["probe"])},
        {"Split": "batch 3 -> batch 2", "detail": "same host", "full": f3(sess["batch3->batch2"]["full"]), "probe": f3(sess["batch3->batch2"]["probe"])},
        {"Split": "batch 1 <-> 2", "detail": "other host",
         "full": f"{f2_halfup(min(b12['full'], b21['full']))}-{f2_halfup(max(b12['full'], b21['full']))}",
         "probe": f"{f2_halfup(min(b12['probe'], b21['probe']))}-{f2_halfup(max(b12['probe'], b21['probe']))}"},
    ]
    for key, label, detail in (
            ("1x", "1x (in-session)", "2,200 dgrams"),
            ("0.5x", "0.5x", "1,000 dgrams"),
            ("2x", "2x", "4,000 dgrams")):
        r = vshift["transfer"][key]
        rows.append({"Split": label, "detail": detail, "full": f3(r["full"]), "probe": f3(r["probe"])})
    emit("table13_session_transfer_volume_shift.csv", ["Split", "detail", "full", "probe"], rows)

    print(f"Exported {len(csv_paths)} table CSVs to {out_dir}")


if __name__ == "__main__":
    main()
