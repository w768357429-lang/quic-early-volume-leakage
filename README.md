# QUIC early-classification traces and analysis code

A reproducible packet-trace corpus plus the code that measures what early QUIC
application classifiers actually learn. All manuscript tables can be exported directly from the committed `results/*.json`
files without installing third-party packages or unpacking traces; full
recomputation from the shipped packet traces is also supported end to end.

---

## 0. Quick start

### Option A — export all 13 manuscript tables to CSV (about 2 seconds, standard library only)

No `pip install` and no trace unpacking are needed:

```bash
python code/export_manuscript_tables.py
```

This writes 13 CSV files (`results/tables/table01_*.csv` … `table13_*.csv`,
corresponding to manuscript Tables 1–13) into `results/tables/`:

```
Exported 13 table CSVs to .../results/tables
```

### Option B — recompute from the shipped packet traces

```bash
python -m pip install -r requirements.txt

# Linux / macOS / Git Bash:
bash run_all.sh                 # add --perm 100 (default) or e.g. --perm 20 for a faster check

# Windows PowerShell:
pwsh -File run_all.ps1          # or: powershell -ExecutionPolicy Bypass -File run_all.ps1
```

The one-command driver unpacks the trace archives with
`code/unpack_traces.py` (skipping `traces/` folders that already exist), runs
the canonical analysis scripts on the shipped traces, writes their JSON files
under `results/`, and finishes by running `export_manuscript_tables.py`.
Runtime on a typical desktop CPU is roughly 15–30 minutes, dominated by repeated
5-fold random-forest fits and the 100 label permutations.

Headline canonical measurements reproduced by Option B (RF = random forest with
300 trees, 5-fold stratified CV):

| Setting | Full early features (16) | Volume-only probe (4) |
|---|---|---|
| Leaked corpus, N = 10 (non-lossy conditions, n = 239) | **0.752 ± 0.065** | **0.773 ± 0.057** |
| Controlled (volume-equalised) corpus, N = 10 (n = 360) | **0.263 ± 0.037** | **0.212 ± 0.014** |
| Controlled corpus, N = 200, in-distribution | **0.954 ± 0.006** | 0.935 ± 0.007 |

Leave-one-cell-out on controlled N = 200 is **0.654** (pooled macro-F1), and the
baseline → 2 % loss transfer on the v1-only subset (§6.6) is **0.617**
(`results/canonical_lossy.json`).

---

## 1. Contents

* **QUIC v1/v2 traces** — `data/`: 9 `traces.tar.gz` archives of newline-delimited
  JSON packet traces (one JSON object per datagram), together with per-directory
  `manifest.jsonl` metadata files (see §2).
* **Kernel-level cross-check** — `code/netem/compare_netem.py` compares relay
  measurements against traces captured under `tc qdisc … netem` on loopback
  (`data/netem/`).
* **Canonical analysis** — the `code/canonical_*.py` scripts and helpers implement
  a single feature extraction and cross-validation convention for the manuscript.
  Scripts from earlier development stages are kept in `code/` for reference.
* **Results and tables** — `results/` holds the committed JSON output of every
  canonical script and `results/tables/` holds the exported manuscript CSV tables.

---

## 2. Datasets

`manifest.jsonl` is the list of flows for each dataset. Analysis scripts iterate
over the manifest and filter on `ok` (`ok: true` for the aioquic sets, `rc == 0` for
`second_impl`).

| Directory | Manifest rows (`ok` / `rc=0`) | Content |
|---|---|---|
| `data/leaked/` | 320 (319) | Volume-confounded family: four profiles differing in request pattern and total volume (web, interactive, video, bulk), four conditions `baseline`, `delay` (30 ms added delay), `lossy` (2 % loss), `limited` (10 Mbps). Non-lossy subset (`baseline`, `delay`, `limited`) has **n = 239** (v1 = **119**, v2 = 120). |
| `data/controlled/` | 360 (360) | Volume-equalised family (~2 MiB on the wire for every profile), conditions `baseline`, `delay`, `limited` (v1 = 240, v2 = 120). |
| `data/delay_sweep/` | 243 (240) | Added-delay sweep over one-way delays of **5, 10, 20, 50 and 100 ms** (`delay_ms` field; 48 `ok` flows per delay, conditions named `delay5` … `delay100`). |
| `data/second_impl/` | 480 (480) | Independent implementation: quic-go over HTTP/3 request/response, 240 flows per `profile` (`original` = volume-confounded, `equal` = volume-equalised) × 3 conditions (`baseline`, `delay`, `limited`, 80 each). |
| `data/netem/base/` | 80 (80) | Kernel `netem` run, no added delay, no user-space relay |
| `data/netem/d5 … d30/` | 80 (80) each | Kernel `netem` runs at 5, 10, 20 and 30 ms one-way delay |
| `data/batch2/`, `data/batch3/` | 240 (240) each | Two further same-host sessions, minutes apart, v1 `baseline`/`delay`/`limited` (80 each), 20 repeats — same-configuration session-transfer check (Table 13). |
| `data/scale05/`, `data/scale20/` | 80 (80) each | `baseline` v1 flows with payload scaled to 0.5× and 2× (request size fixed) — volume-shift check (Table 13). |

The session-transfer and volume-shift scripts (`canonical_sessions.py`,
`canonical_crossbatch.py`, `canonical_volume_shift.py`) can also be run on the
corresponding trace directories with `--with-external-traces`
(`-WithExternalTraces`). Their committed outputs (`canonical_sessions.json`,
`canonical_crossbatch.json`, `canonical_volume_shift.json`) are included and used
for Table 13.

Manifest fields (aioquic families): `flow_id`, `version` (string `"1"` or `"2"`),
`app`, `condition`, `repeat`, `delay_ms`, `loss_pct`, `bw_mbps`, `ok`,
`duration_s`, `n_datagrams`.

---

## 3. Trace format

Each unpacked trace file is `traces/<flow_id>.jsonl`, written in capture order
and typically holding a few hundred to ~2,000 lines. One JSON object per datagram:

```json
{"t": 1114.612387, "dir": "up", "size": 264, "h0": "0xc0",
 "long": true, "pkt_type": 0, "version": 1798521807,
 "dcid_len": 8, "scid_len": 0}
```

| Field | Meaning |
|---|---|
| `t` | seconds on a monotonic clock |
| `dir` | `up` (client → server) or `dn` (server → client) |
| `size` | UDP payload length in bytes |
| `h0` | first header byte |
| `long` | QUIC long header present |
| `pkt_type` | long-header packet type (0 Initial, 1 0-RTT, 2 Handshake, 3 Retry) |
| `version` | 1 or 1798521807 (`0x709a50cf`, v2) |
| `dcid_len`, `scid_len` | connection-ID lengths, long headers only |

---

## 4. Usage

### Unpack traces cross-platform

```bash
python code/unpack_traces.py            # extracts all 9 archives to <dir>/traces/; skips existing traces/
python code/unpack_traces.py --force    # re-extract even if traces/ already exists
```

`unpack_traces.py` uses only the Python standard library (Python's `tarfile`, so
it works on Windows as well as Linux/macOS). Manual `tar` extraction is equivalent,
for example for the four main sets plus netem:

```bash
for d in leaked controlled delay_sweep second_impl; do tar -xzf data/$d/traces.tar.gz -C data/$d; done
for g in base d5 d10 d20 d30; do tar -xzf data/netem/$g/traces.tar.gz -C data/netem/$g; done
```

### Run canonical scripts individually or as one pipeline

After unpacking (`python -m pip install -r requirements.txt`):

```bash
bash run_all.sh            # or on Windows: pwsh -File run_all.ps1
```

Optional flags (long form for `run_all.sh`, PascalCase switch for `run_all.ps1`):

| Option | `run_all.sh` | `run_all.ps1` | Effect |
|---|---|---|---|
| Permutation count | `--perm N` | `-Perm N` | Number of label permutations in `compute_table_extras.py` (default 100). Only affects the permutation-null block of `table_extras.json` and its inline check. |
| Re-unpack archives | `--force-unpack` | `-ForceUnpack` | Pass `--force` to `unpack_traces.py` |
| 1D-CNN baseline | `--with-cnn` | `-WithCnn` | Run `canonical_cnn.py` (requires `torch`). Skipped by default; `results/canonical_cnn.json` is shipped. |
| Legacy pipeline | `--include-legacy` | `-IncludeLegacy` | Also run non-canonical `repro_extras.py` |
| Additional batch scripts | `--with-external-traces` | `-WithExternalTraces` | Also run `canonical_sessions.py`, `canonical_crossbatch.py` and `canonical_volume_shift.py` when the corresponding batch trace directories are present |

Set the `PYTHON` environment variable to choose a Python executable for
`run_all.sh` / `run_all.ps1`.

The kernel-level `netem` comparison can also be run standalone:

```bash
python code/netem/compare_netem.py --base data/netem/base \
  --delay data/netem/d5:5 data/netem/d10:10 data/netem/d20:20 data/netem/d30:30 \
  --json results/results_netem.json
```

Each `--delay` argument is a single `DIR:MS` pair.

Environment variables honoured by the canonical scripts:

* `QUIC_CT_WS` — corpus root (the directory containing `leaked/`, `controlled/`, …).
  Defaults to the repository root. Note that several canonical scripts also write
  their output JSON under `$QUIC_CT_WS/results/` (and `run_all.*` pass `--out`
  explicitly to the scripts that support it), so point `QUIC_CT_WS` at a writable
  workspace if you keep data outside the repository.
* `QUIC_CT_SECOND_IMPL` — override location of the `second_impl` dataset for
  `canonical_tables.py` (defaults to `<QUIC_CT_WS>/data/second_impl`).
* `DATA_LEAKED` / `DATA_CONTROLLED` — dataset paths used by legacy scripts such as
  `repro_extras.py` (and passed to it by `run_all.*` with `--include-legacy`).

Regenerating traces from scratch requires Linux with `tcpdump` and `tc` for the
netem runs plus the collection tools; all analysis above runs from the shipped
traces and needs only Python.

---

## 5. Repository layout

```
run_all.sh / run_all.ps1      end-to-end canonical reproduction driver
code/
  unpack_traces.py            stdlib-only extractor for all traces.tar.gz archives
  export_manuscript_tables.py exports all 13 manuscript table CSVs from results/*.json
                              (pure stdlib; runs in about 2 seconds)
  compute_table_extras.py     Table 6 N=200 fold scores, paired t-test raw p and Holm
                              p-values, v1-only LOCO cell-clustered CI (Table 12),
                              and the fixed-fold label-permutation null (§6.2)
  canonical_pipeline.py       shared feature extractor feat(), loader and CV for the
                              canonical pipeline (writes canonical_results.json)
  canonical_window.py         macro-F1 versus observation budget (canonical_window.json)
  canonical_probe_budget.py   full vs four-feature probe at every budget N = 10..1000
  canonical_tables.py         cross-condition models, per-class cross-condition,
                              second implementation, balanced v1-only subset
                              (writes canonical_tables.json; see table map below)
  canonical_adapt.py          adaptation variants on baseline -> delay (canonical_adapt.json)
  canonical_adapt_pairs.py    all ordered condition pairs, three alignments
  canonical_c1.py             volume residualization and correlation ablation
  canonical_c1_cvsafe.py      correlation ablation with feature ranking fitted per fold
  canonical_ci.py             repeat-clustered bootstrap CIs
  canonical_grouped.py        instance / repeat-grouped / cell-held-out splits + grouped CIs
  canonical_grouped_second.py grouped split check per quic-go profile setting
  canonical_cnn.py            seeded 1D-CNN baseline (optional; requires torch)
  canonical_lossy.py          baseline -> 2 % loss transfer (writes canonical_lossy.json)
  canonical_sessions.py       same-host session transfer (needs batch2/batch3 traces)
  canonical_crossbatch.py     cross-host transfer (needs batch2/batch3 traces)
  canonical_volume_shift.py   1x -> 0.5x / 2x transfer (needs scale05/scale20 traces)
  perclass_ci.py              per-class P/R/F1 and 2,000-resample bootstrap CIs at N=200
                              (writes perclass_ci.json)
  make_fillable_numbers.py    full vs probe at every fully filled budget + LOCO CIs
  make_truncation_table.py    share of flows that cannot fill each budget
  measure_class_bytes.py      payload and wire bytes per class
  netem/compare_netem.py      netem vs relay comparison (writes results_netem.json)
  repro_extras.py             earlier pipeline helper (skipped by default)
  analysis_full.py, features.py, train.py, eval.py, window_scan.py, cnn_baseline.py,
  delay_curve.py, adapt_experiment.py, analyze_second.py, leakage_audit.py,
  stage_b_analysis.py, stage_c1_residualize.py, stage_c1b_corr.py
                              earlier exploration scripts (not used for manuscript
                              table exports; kept for provenance)
data/                         trace archives, manifests and netem subsets
results/
  *.json                      committed canonical outputs (and legacy JSON outputs
                              from earlier pipeline versions, kept unchanged)
  perclass_ci.json            per-class metrics + CIs (newly exported to JSON)
  canonical_lossy.json        baseline -> lossy transfer scores (newly exported to JSON)
  table_extras.json           Table 6 statistics, LOCO v1-only CI and permutation null
  tables/
    table01_*.csv … table13_*.csv
```

### Canonical script → JSON → manuscript table map

Two roots matter for the scripts: the repository root (`<repo>/`, containing
`code/`, `data/` and `results/`) and the corpus root (`QUIC_CT_WS`, containing
`leaked/manifest.jsonl`, `controlled/manifest.jsonl`, …). They coincide when using
`data/` in place.

| Manuscript item | Source script(s) | JSON file(s) and keys |
|---|---|---|
| Table 1 (unfillable share per budget) | `make_truncation_table.py` | `canonical_truncation.json` (`controlled`, `leaked`) |
| Table 2 (leaked vs controlled at N = 10) | `canonical_pipeline.py`, `canonical_cnn.py` (optional, JSON shipped) | `canonical_results.json` (`t2_n10`, keys `leaked\|LR` … `controlled\|LGB`) and `canonical_cnn.json` (`leaked_N10`, `controlled_N10`) |
| Table 3 (full vs volume probe at fully filled budgets) | `make_fillable_numbers.py` | `canonical_fillable.json` (`probe_table`) |
| Table 4 (per-class P/R/F1 and CIs) | `perclass_ci.py` | `perclass_ci.json` (`per_class`) |
| Table 5 (confusion matrix at N = 200) | `canonical_pipeline.py` | `canonical_results.json` (`t5_cm`) |
| Table 6 (ablation + p-values) | `canonical_pipeline.py`, `compute_table_extras.py` | fold means/std in `canonical_results.json` (`t6_ablation`) / `table_extras.json` (`ablation_N200`); raw and Holm p in `table_extras.json` |
| Table 7 (classifiers × setting at N = 200) | `canonical_tables.py` | `canonical_tables.json` key **`t7`** |
| Table 8 (per-class cross-condition F1) | `canonical_tables.py` | `canonical_tables.json` key **`t8`** |
| Table 9 (adaptation variants) | `canonical_adapt.py` | `canonical_adapt.json` (`no_adaptation`, `ttn_corrected`, `coral`, `size_only`, `plus_limited`) |
| Table 10 (ordered condition pairs) | `canonical_adapt_pairs.py` | `canonical_adapt_pairs.json` |
| Table 11 (aioquic vs quic-go) | `canonical_tables.py` (+ `canonical_pipeline.py` for aioquic N = 10 values) | `canonical_tables.json` key **`t10`** (quic-go `original`/`equal` rows) and `canonical_results.json` `t2_n10` (aioquic rows) |
| Table 12 (balanced v1-only subset) | `canonical_tables.py`, `canonical_ci.py`, `make_fillable_numbers.py`, `compute_table_extras.py` | `canonical_tables.json` key **`t11`**, `canonical_ci.json` (`indist`), `canonical_results.json` (`t2_n10`), `canonical_fillable.json` (`loco_cell_ci`), `table_extras.json` (`loco_v1_cell_ci`) |
| Table 13 (session transfer and volume shift) | `canonical_sessions.py`, `canonical_crossbatch.py`, `canonical_volume_shift.py` (JSONs shipped) | `canonical_sessions.json`, `canonical_crossbatch.json`, `canonical_volume_shift.json` |
| §6.2 inline permutation null | `compute_table_extras.py` | `table_extras.json` (`permutation_controlled_N200`) |
| §6.6 baseline → 2 % loss (0.617) | `canonical_lossy.py` | `canonical_lossy.json` (`'v1 only'.lossy` = 0.617, all-versions = 0.591) |

Notes on JSON keys:
* `canonical_tables.py` reads `canonical_cnn.json` (already committed), so it runs
  without `torch` as long as `data/second_impl/traces/` is unpacked (or
  `QUIC_CT_SECOND_IMPL` points to an unpacked copy).

---

## 6. Environment

Python 3.11+. Active dependencies in `requirements.txt`:

* `numpy`, `pandas`, `scikit-learn`, `scipy`, `lightgbm` — used by the canonical
  scripts (`lightgbm` is needed for the LightGBM rows in Tables 2 and 7 and the
  ablation candidate set).
* `torch` (optional) — only for `canonical_cnn.py` (`--with-cnn` / `-WithCnn`).
  `results/canonical_cnn.json` is shipped so CNN rows of Tables 2 and 7 are
  exported without it.
* `aioquic==1.7.2` and `scapy` — only needed for live packet capture (Linux
  `tcpdump`/`tc`). They are listed as comments in
  `requirements.txt` rather than active requirements because installing aioquic
  from source on some platforms requires a Rust toolchain.

`export_manuscript_tables.py` itself uses only the Python standard library.

Models are random forests with 300 trees (`random_state=0`) and 5-fold stratified
cross-validation (`shuffle=True, random_state=0`) unless a script states otherwise
(for example LightGBM in `canonical_tables.py`). Setting `PYTHONHASHSEED` is not
required.

---

## 7. License

Code: MIT (`LICENSE`). Traces and result files: CC BY 4.0.

---

## 8. Citation

If you use the traces, the code or the numbers in `results/`, please cite the
repository and the paper it accompanies.

```bibtex
@misc{wu2026quicartifact,
  title        = {Early {QUIC} classification: profile or transfer volume? (artifact)},
  author       = {Wu, Junyi and Hou, Chengqi and Chen, Jiayang and
                  Liu, Tianshun and He, Lei and Hu, Bingli},
  year         = {2026},
  version      = {1.1.1},
  howpublished = {\url{https://github.com/w768357429-lang/quic-early-volume-leakage}},
  note         = {Packet traces, analysis code and the canonical pipeline for
                  "Diagnosing Transfer-Volume Leakage in Early QUIC Traffic
                  Classification: A Two-Implementation Benchmark"}
}
```

The accompanying manuscript is

> J. Wu, C. Hou, J. Chen, T. Liu, L. He, B. Hu, *Diagnosing Transfer-Volume
> Leakage in Early QUIC Traffic Classification: A Two-Implementation Benchmark*,
> submitted to Computer Networks, 2026.

Version history:

* **1.1.0** (2026-12-02) corresponds to the revised manuscript (contribution list,
  terminology section, session-transfer and volume-shift experiments included).
* **1.1.1** (2026-12-26) aligns reproduction tooling and documentation with the
  canonical pipeline: cross-platform `unpack_traces.py` (including `second_impl`
  and netem subsets), one-command `run_all.sh` / `run_all.ps1` drivers, JSON export
  for previously stdout-only scripts (`perclass_ci.json`, `canonical_lossy.json`),
  `compute_table_extras.py` for Table 6 statistics and Table 12 cell-clustered CIs,
  `export_manuscript_tables.py` exporting all 13 manuscript tables with a
  cell-level verification report, dependency and dataset-count documentation
  fixes, and removal of internal working notes from code docstrings. No canonical
  statistical or feature-extraction logic was changed (all 29 regenerated canonical
  JSON files match the 1.1.0 committed files byte for byte).

Machine-readable citation metadata is in `CITATION.cff`.
