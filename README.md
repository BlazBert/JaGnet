# JaGNet: Detection, Identification and Position Error Correction of GNSS Jamming with Deep Temporal Graphs

JaGNet is a single-layer heterogeneous graph convolutional LSTM over star graphs of a GNSS receiver and its satellites.
From the standard navigation output of the receiver (NMEA or an equivalent binary protocol such as UBX), it

- **detects** jamming,
- **identifies** the jammer type (CW, 3×CW, FM) and power (−45 to −70 dBm), and
- **corrects** the reported position, only in windows identified as jammed.

This repository contains the code of the paper, from parsing the receiver logs to the tables of the results.

## Repository structure

```text
├── src/
│   ├── jagnet.py                   # complete pipeline: UBX parsing, graph construction, JaGNet, baselines, training,
│   │                               # evaluation, ablation, transfer experiments and reports (Tables II, IV to VIII, X)
│   ├── run_multiconstellation.sh   # GPS + Galileo + BeiDou satellites as graph nodes (Table IX)
│   ├── check_same_windows.py       # checks that the GPS-only and multi-constellation runs use identical windows
│   ├── jammertest_detect.py        # detection over the air: Jammertest 2024 (Table III)
│   ├── antarctica_detect.py        # detection over the air: Laura Bassi cruise (Table III)
│   ├── antarctica_summary.py       # summary of the cruise predictions (Table III)
│   ├── threshold_detect.py         # non-learned reference for the field tests: GPS C/N0 threshold (Table III)
│   ├── bench_pi.py                 # model size, MFLOP and inference latency (Table XI)
│   ├── ubx_audit.py                # statistics of the recordings (Section V-A)
│   ├── detection_physics.py        # C/N0 degradation per jammer type and power (Section VI-G)
│   └── memory_history.py           # GPS satellites that lost lock within a window (Section VI-G)
├── docs/
│   ├── reproduce.md                # commands for every table and result of the paper
│   └── raspberry_pi_benchmark.md   # setting up a Raspberry Pi 5 for the latency benchmark
├── data/README.md                  # datasets and the expected folder layout
├── requirements.txt
├── LICENSE                         # Apache License 2.0
└── THIRD_PARTY_NOTICES.md
```

All scripts are run from the repository root, e.g. `python3 src/jagnet.py --help`. They read the data from `data/` and
write to `results/` by default (both are excluded from git).

## Installation

Python 3.9 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch Geometric is used without its optional compiled extensions, and the heterogeneous graph LSTM is included in
`src/jagnet.py`, so `torch_geometric_temporal` is not needed. A GPU is optional: the models are small, and the experiments
run as many parallel CPU jobs (`--workers`).

## Data

The laboratory dataset (1,615 hardware-in-the-loop recordings of a u-blox MAX-M10S receiver under CW, 3×CW and FM jamming
at six powers, at six static locations and on eleven railway and bus routes) is available on Zenodo:
[doi:10.5281/zenodo.24774870](https://doi.org/10.5281/zenodo.24774870). The two over-the-air datasets used for the
detection tests are public as well. See [`data/README.md`](data/README.md) for the downloads and the expected layout.

## Quick start

```bash
# parse the static recordings, train JaGNet and the baselines (ten seeds, leave-one-location-out), report
python3 src/jagnet.py prep   --data-root data --out results/final
python3 src/jagnet.py run    --out results/final --device cpu --workers 32
python3 src/jagnet.py report --out results/final          # -> results/final/report.md
```

The defaults are the settings of the paper. Runs are resumable: finished jobs are cached in `<out>/jobs/` and skipped,
and several processes can share one output folder. [`docs/reproduce.md`](docs/reproduce.md) lists the commands for every
table of the paper.

## Paper

I. Kesić, A. Blatnik, C. Fortuna and B. Bertalanič, “JaGNet: Detection, Identification and Position Error Correction of
GNSS Jamming with Deep Temporal Graphs,” *IEEE Transactions on Mobile Computing*, accepted for publication.

## License

The code is released under the Apache License 2.0 ([`LICENSE`](LICENSE)). `src/jagnet.py` includes a class adapted from
PyTorch Geometric Temporal under the MIT License ([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). The dataset on
Zenodo is released under CC BY 4.0.
