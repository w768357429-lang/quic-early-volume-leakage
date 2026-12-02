# QUIC early-classification traces and analysis code

A reproducible packet-trace corpus plus the code that measures what early QUIC
application classifiers actually learn. Everything needed to regenerate the
numbers in `results/` is contained in this repository; re-running the testbed is
not required.

---

## 0. Verify in five minutes

```bash
python -m pip install numpy pandas scikit-learn scipy
tar -xzf data/leaked/traces.tar.gz     -C data/leaked
tar -xzf data/controlled/traces.tar.gz -C data/controlled
python code/repro_extras.py --perm 10
```

Expected stdout:

```
volume-only  leaked full 0.757 | leaked vol-only 0.73 | ctrl vol-only 0.216
CV instance_level     pooled=0.957
CV leave_one_cell_out pooled=0.657
```

The first line is the headline measurement: a four-feature volume-only baseline
(cumulative bytes and packet counts of the first ten datagrams per direction)
reaches 0.730 of the 0.757 obtained by the full early feature set on the
volume-confounded corpus, and falls to 0.216 once total volume is equalised.
Use `--perm 100` for the full permutation null; the count affects only that line.

---

## 1. Contents

* **QUIC v1/v2 testbed** — an aioquic echo client/server behind a user-space UDP
  relay that logs every datagram and injects delay, loss or bandwidth shaping.
  The harness itself is not part of this package; the traces it produced are
  (`data/`), and the collection code is available from the authors on request.
* **Kernel-level cross-check** — `code/netem/compare_netem.py` compares the relay
  run against traces captured under `tc qdisc … netem` on loopback. The capture
  and pcap-conversion scripts are likewise available on request.
* **Traces** — `data/`: 1,799 flows in six datasets (see §2), stored as
  newline-delimited JSON, one line per datagram.
* **Analysis** — `code/`: feature extraction, model training, the observation
  budget sweep, per-class metrics with bootstrap intervals, and the ablation.
* **Results** — `results/`: the exact JSON that each script writes, including
  the train/test index sets of every cross-validation split.

---

## 2. Datasets

| Directory | Flows | Content |
|---|---|---|
| `data/leaked/` | 319 | volume-confounded family: four profiles that differ in both request pattern and total volume (web 8×2 KB, interactive 20×64 B, video 3×200 KB, bulk 1×2 MB), four conditions (baseline, 30 ms delay, 2 % loss, 10 Mbps) |
| `data/controlled/` | 360 | volume-equalised family: ~1 MiB total for every profile (16×64 KB, 64×16 KB, 5×200 KB, 1×1 MiB), three conditions (baseline, 30 ms delay, 10 Mbps) |
| `data/delay_sweep/` | 240 | latency sweep over 0, 5, 10, 20, 30, 50, 100 ms |
| `data/netem/base/` | 80 | kernel-level run, no delay, no relay in the path |
| `data/netem/d5 … d30/` | 4 × 80 | kernel-level runs at 5, 10, 20, 30 ms one-way delay |
| `data/second_impl/` | 480 | independent stack: quic-go over real HTTP/3 request/response, same four profiles and three conditions (baseline, 30 ms delay, 10 Mbps), collected in interleaved order |
| `data/batch2/`, `data/batch3/` | 240 each | two further collection sessions on the same machine, minutes apart, v1, baseline/delay/limited, twenty repeats: the same-configuration session-transfer check |
| `data/scale05/`, `data/scale20/` | 80 each | baseline only, request count scaled to half and twice the payload (request size fixed): the volume-shift check |

The controlled family is not a fully crossed design: per-class totals are
100, 100, 80, 80 and per-condition totals 160, 120, 80, because video and bulk
were not collected under v2 delay. All metrics are macro-averaged, and per-class
values are reported alongside.

Each dataset directory contains:

```
manifest.jsonl     one JSON object per flow
traces.tar.gz      unpacks to traces/<flow_id>.jsonl
```

`manifest.jsonl` fields: `flow_id`, `app`, `condition`, `repeat`, `version`,
`delay_ms`, `loss_pct`, `bw_mbps`, `ok`, `duration_s`, `n_datagrams`.

---

## 3. Trace format

One JSON object per datagram:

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
| `version` | 1 or 1798521807 (v1 / v2) |
| `dcid_len`, `scid_len` | connection-ID lengths, long headers only |

Files are written in capture order. A flow typically holds ~2,000 datagrams.

---

## 4. Usage

```bash
python -m pip install -r requirements.txt

# unpack (16 MB compressed -> ~290 MB)
for d in leaked controlled delay_sweep; do tar -xzf data/$d/traces.tar.gz -C data/$d; done
for g in base d5 d10 d20 d30;           do tar -xzf data/netem/$g/traces.tar.gz -C data/netem/$g; done

# volume-only baseline, permutation null, ablation with Holm correction,
# and the three cross-validation schemes
python code/repro_extras.py --perm 100

# kernel-level netem sweep vs the relay run
python code/netem/compare_netem.py --base data/netem/base \
    --delay data/netem/d5:5 data/netem/d10:10 data/netem/d20:20 data/netem/d30:30 \
    --json results/results_netem.json
```

Dataset locations can be overridden with `DATA_LEAKED` / `DATA_CONTROLLED`.

Regenerating the datasets requires Linux with `tcpdump` and `tc` for the netem
runs; the analyses above need only the traces shipped here.

---

## 5. Repository layout

```
code/
  repro_extras.py         volume-only baselines, permutation null, ablation + Holm,
                          three CV schemes  (main entry point)
  analysis_full.py        leakage / budget / ablation / cross-condition pipeline
  features.py             feature extraction from traces
  train.py, eval.py       model training and evaluation helpers
  window_scan.py          observation-budget sweep
  perclass_ci.py          per-class precision/recall/F1 with bootstrap CIs
  cnn_baseline.py         1D-CNN baseline
  delay_curve.py          latency sweep
  adapt_experiment.py     six adaptation variants on baseline->delay
  adapt_experiment2.py    CORAL on every ordered condition pair, bootstrap CIs
  analyze_second.py       second-implementation check (aioquic vs quic-go)
  leakage_audit.py        one-command volume-leakage audit for any trace set
  stage_b_analysis.py     balanced v1-only re-analysis, grouped bootstrap
  stage_c1_residualize.py volume residualization (train-time intervention)
  stage_c1b_corr.py       feature ranking by correlation with early volume
  canonical_pipeline.py   single feature implementation + loader + CV used for
                          every number in the manuscript
  canonical_window.py     observation-budget sweep (writes canonical_window.json)
  canonical_probe_budget.py  the four-feature volume probe at every budget
  canonical_tables.py     Tables 7/8/10/11 (per-class, ablation, pairs, balanced)
  canonical_adapt.py      adaptation variants, per-domain standardisation, CORAL
  canonical_adapt_pairs.py   every ordered condition pair, three alignments
  canonical_c1.py         volume residualization + correlation ablation
  canonical_ci.py         grouped bootstrap CIs (repeat as the resampling unit)
  canonical_cnn.py        seeded 1D-CNN baseline
  canonical_grouped.py    instance / repeat-grouped / cell-held-out schemes,
                          grouped bootstrap intervals
  canonical_grouped_second.py  the same split comparison per quic-go
                          profile setting (confounded / equalized)
  canonical_c1_cvsafe.py  volume-correlation ablation with the ranking
                          recomputed inside each training fold
  canonical_lossy.py      baseline -> lossy transfer
  canonical_sessions.py   session transfer between two collections on the same host
  canonical_crossbatch.py cross-host transfer (batch 1 vs the new batches)
  canonical_volume_shift.py  train on 1x, test on 0.5x and 2x payload
  make_fillable_numbers.py   full vs probe at every fillable budget
  make_truncation_table.py   share of flows that cannot fill each budget
  measure_class_bytes.py  payload vs wire bytes per class (writes
                          canonical_bytes.json)
  netem/
    compare_netem.py      netem vs relay comparison (writes results_netem.json)
data/                     six datasets (§2)
results/
  results_extras.json     volume-only, permutation, ablation + Holm, CV schemes
  results_folds.json      exact train/test index sets for all three CV schemes
  results_netem.json      netem sweep: gap, sigma shift, same/cross-condition F1
  adapt_results.json      adaptation variants, baseline->delay
  adapt_results2.json     CORAL on all six ordered pairs
  second_impl_N10.json    aioquic vs quic-go at N = 10
  stage_b_v1only.json     balanced-subset numbers and lossy transfer
  stage_c1_residual.json  residualization and placebo controls
  stage_c1b_correlation.json  Spearman ranking, top-4 / bottom-4 accuracies
  canonical_results.json  leakage at N=10/200, per-class, ablation, cross-condition
  canonical_window.json   macro-F1 versus budget, both families
  canonical_probe_budget.json  volume probe versus full model at every budget
  canonical_tables.json   the four manuscript tables, machine-readable
  canonical_ci.json       grouped bootstrap intervals
  canonical_figs.json     the numbers Figure 8 and the ablation figure plot,
                          plus per-condition in-distribution macro-F1
  feature_manifest.json   each feature's variance per budget, so a
                          "sixteen-feature"/"four-feature" claim is checkable
  canonical_adapt.json    adaptation variants, corrected per-domain standardisation
  canonical_adapt_pairs.json  all ordered pairs, three alignments
  canonical_c1.json       residualization and correlation ranking
  canonical_grouped.json  the three split schemes and grouped bootstrap CIs
  canonical_grouped_second.json  per-profile grouped results for quic-go
  canonical_c1_cvsafe.json  correlation ablation with per-fold selection
  canonical_cnn.json      seeded 1D-CNN results
  canonical_bytes.json    payload and wire bytes per class, the source of the
                          1 MiB / 2.07 MiB statement in Section 5.3
  canonical_truncation.json  share of truncated flows per budget and family
  canonical_fillable.json full vs probe macro-F1 at every fillable budget, plus
                          the paired and cell-clustered intervals
  canonical_sessions.json session transfer, same host and across hosts
  canonical_crossbatch.json  cross-host transfer matrix
  canonical_volume_shift.json  1x -> 0.5x / 2x transfer results
```

---

## 5a. What is not in this package

Data collection code — the aioquic echo client/server, the UDP relay, the
quic-go HTTP/3 client and server, and the VM provisioning scripts — is not
included. The traces those tools produced are included in full (`data/`), and
the analysis in this package reproduces every table and number in the paper from
them. The collection code is available from the authors on request.

## 5b. Canonical pipeline

Every number in the manuscript is produced by the `canonical_*` scripts, so a
reader can regenerate the tables from the traces:

```bash
export QUIC_CT_WS=$(pwd)                 # repository root
python code/canonical_pipeline.py        # Tables 2, 4, 6, 7 and the ablation
python code/canonical_window.py          # macro-F1 versus budget
python code/canonical_probe_budget.py    # the volume probe at every budget
python code/canonical_tables.py          # Tables 7, 8, 10, 11
python code/canonical_adapt.py           # adaptation variants
python code/canonical_adapt_pairs.py     # every ordered condition pair
python code/canonical_ci.py              # grouped bootstrap intervals
python code/canonical_cnn.py             # 1D-CNN baseline (needs torch)
```

Figure values live in `results/canonical_figs.json`; the plotting scripts are
not shipped because they only render those numbers, and every value they draw
is listed in that file. `results/feature_manifest.json` records each feature's
variance at every budget, which is what a claim such as "four-feature probe"
has to be checked against.

`canonical_tables.py` needs the second-implementation traces unpacked at
`data/second_impl/traces/`; set `QUIC_CT_SECOND_IMPL` to point elsewhere.
The volume probe is four features: cumulative upstream and downstream bytes and
datagram counts over the first N datagrams in each direction.

---

## 6. What the scripts produce

| Measurement | Produced by | Field in `results/` |
|---|---|---|
| Volume-only baseline (0.730 / 0.757 / 0.216) | `repro_extras.py` | `volume_only` |
| Label-permutation null (mean 0.247, max 0.315) | `repro_extras.py` | `permutation` |
| Ablation with raw and Holm-adjusted p-values | `repro_extras.py` | `ablation` |
| Instance / repeat-grouped / leave-one-cell-out CV | `repro_extras.py` | `cv_variants` |
| Budget sweep, N = 10 … 1000 | `window_scan.py` | — |
| Per-class metrics and confusion matrix at N = 200 | `perclass_ci.py` | — |
| Feature drift | `analysis_full.py`, `features.py` | — |
| Kernel-level netem sweep (gap, sigma, same/cross F1) | `compare_netem.py` | `results_netem.json` |

Headline values, reproduced by the commands in §4:

| Setting | Macro-F1 |
|---|---|
| Leaked corpus, full early features, N = 10 | 0.757 ± 0.037 |
| Leaked corpus, volume-only (4 features) | 0.730 ± 0.050 |
| Controlled corpus, volume-only | 0.216 ± 0.020 (chance) |
| Controlled corpus, N = 200, instance-level CV | 0.957 ± 0.009 |
| Controlled corpus, N = 200, repeat-grouped CV | 0.954 ± 0.039 |
| Controlled corpus, N = 200, leave-one-cell-out | 0.657 (pooled) |

---

## 7. Environment

Python 3.11 with `numpy`, `pandas`, `scikit-learn`, `scipy`. `lightgbm` is
needed for the LightGBM rows and `torch` only for `canonical_cnn.py`. `aioquic==1.7.2`
and `scapy` are needed only for data collection (`code/gen`, `code/netem`).

Models are random forests with 300 trees; cross-validation is 5-fold stratified
with a fixed seed. Changing the fold seed moves the full-set macro-F1 by at most
0.003, so differences below that level are not interpreted.

---

## 8. License

Code: MIT (`LICENSE`). Traces and result files: CC BY 4.0.
