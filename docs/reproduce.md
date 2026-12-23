# Reproducing the results of the paper

All commands run from the repository root. The laboratory recordings are expected in `data/` and the field datasets as
described in [`../data/README.md`](../data/README.md). Every run writes its configuration to `<out>/config.json`, and
later commands on the same folder must use the same settings (the script refuses otherwise). Runs are resumable and can be
spread over several processes or machines that share the output folder. `--workers` sets the number of parallel CPU jobs.
On a machine with a GPU, prefix CPU runs with `CUDA_VISIBLE_DEVICES=`, so that the workers do not open CUDA contexts.

The defaults are the settings of the paper: GPS satellites with [C/N0, azimuth, elevation], 1 Hz, windows of 10 epochs
with stride 10, hidden size 64, Adam (learning rate 1e-3, weight decay 1e-2), Smooth L1 loss (beta 1e-2) plus
cross-entropy, mini-batches of 16, at most 60 epochs with early stopping (patience 6), ten seeds. The receiver input is
chosen from the cache: none at the static locations, position, speed and heading on the routes.

## 1. Static scenario: six locations, leave-one-location-out

```bash
python3 src/jagnet.py prep      --data-root data --out results/final
python3 src/jagnet.py run       --out results/final --device cpu --workers 40
python3 src/jagnet.py indicator --out results/final     # the receiver's own interference monitor
python3 src/jagnet.py report    --out results/final     # -> results/final/report.md, report.csv, paired_cells.csv
```

`run` trains JaGNet (`multi`), JaGNet without the identification head (`pooled`), the correction head per jamming setting
(`cor_<setting>`, the oracle with the true setting in Table VI) and the four baselines with two heads (`base2_gcnn`,
`base2_tsmixer`, `base2_st`, `base2_tst`). All models use the same data, splits, targets, receiver input, loss, optimizer,
batch size, early stopping and seeds. `--models multi,base2_` restricts a run to the given prefixes.

## 2. Kinematic scenario: eleven routes, held-out repetition

```bash
python3 src/jagnet.py prep        --mode route --data-root data --out results/routes
python3 src/jagnet.py run         --out results/routes --device cpu --workers 32
python3 src/jagnet.py indicator   --out results/routes
python3 src/jagnet.py report      --out results/routes
python3 src/jagnet.py rail-report --out results/routes  # railway accuracy (Section VI-C)
```

Each route is trained on repetitions 1 to 3, validated on repetition 4 and tested on repetition 5. The truth trajectory
`<route>.nmea` is read from `--data-root` and aligned with the receiver output by GPS time.

## 3. New routes, calibration and jammers left out of training

```bash
python3 src/jagnet.py transfer --out results/routes --device cpu --workers 48 --exp route --models multi,base2_tst
python3 src/jagnet.py transfer --out results/routes --device cpu --workers 48 --exp jammer
python3 src/jagnet.py transfer --out results/final  --device cpu --workers 32 --exp jammer
python3 src/jagnet.py transfer-report --out results/routes   # -> results/routes/transfer/transfer.md
python3 src/jagnet.py transfer-report --out results/final
```

`--exp route` trains, for every route, a model on the ten other routes (new route, Section VI-D), and for the routes of
`--calib-routes` (FE–UKC and T07) models trained from scratch on k recordings of the route (`--ks 4,10,19,38,57`,
Table VII). `--exp jammer` leaves one jammer type (CW, 3×CW, FM) or power (−45 or −70 dBm) out of training and validation
(Table VIII).

## 4. Multi-constellation inputs (Table IX)

```bash
mkdir -p logs && W=48 bash src/run_multiconstellation.sh > logs/multiconstellation.log 2>&1
```

GPS, Galileo and BeiDou satellites become nodes, with the constellation and the used-in-fix flag as extra features.
`--epoch-gnss G` keeps exactly the epochs and windows of the GPS-only runs, and `check_same_windows.py` verifies this
before training. Table IX compares `results/final/report.md` and `results/routes/report.md` (GPS only) with
`results/final_gec/report.md` and `results/routes_gec/report.md` (mean MAE and exact-setting accuracy of JaGNet and of the
Set Transformer + LSTM).

## 5. Ablation study (Table X)

```bash
mkdir -p results/abl results/routes_abl
cp results/final/cache.pkl  results/abl/
cp results/routes/cache.pkl results/routes_abl/

# static: all variants, six locations
python3 src/jagnet.py ablation --out results/abl --device cpu --workers 48

# kinematic: all variants on FE-UKC
python3 src/jagnet.py ablation --out results/routes_abl --device cpu --workers 32 --folds FE_UKC_dynamic
# kinematic: the proposed model and the variants compared on all eleven routes (Section VI-G)
python3 src/jagnet.py ablation --out results/routes_abl --device cpu --workers 32 \
        --variants jagnet_proposed,w_o_edges_w_10,w_o_message_passing_pooled_satellite_features_w_10,satellite_mesh_with_receiver_inputs_w_10

python3 src/jagnet.py ablation-report --out results/abl                                 # static columns
python3 src/jagnet.py ablation-report --out results/routes_abl --folds FE_UKC_dynamic   # FE-UKC columns
python3 src/jagnet.py ablation-report --out results/routes_abl                          # all eleven routes
```

Each variant is the two-head model with one change (`ABLATIONS` in `src/jagnet.py`), evaluated on the windows that end at
least 30 s after jammer switch-on, so that all window lengths are compared on the same windows. `--variants` restricts a
run to a subset (names or slugs).

## 6. Detection over the air (Table III)

The models are trained on the static laboratory recordings (`results/final/cache.pkl`) and applied to the field data.

```bash
python3 src/jammertest_detect.py --cache results/final/cache.pkl --jt data/GNSS_DATASET_JAMMING_SPOOFING/Jamming \
        --models multi,base2_gcnn,base2_tsmixer,base2_st,base2_tst --seeds 5 --workers 10 --threads 4 > results/jammertest_detect.md
python3 src/antarctica_detect.py --cache results/final/cache.pkl --cruise data/laura_bassi \
        --models multi,base2_gcnn,base2_tsmixer,base2_st,base2_tst --seeds 5 --workers 20 --threads 4 \
        --save results/antarctica_pred.npz > results/antarctica_detect.md
python3 src/threshold_detect.py  --cache results/final/cache.pkl --jt data/GNSS_DATASET_JAMMING_SPOOFING/Jamming \
        --cruise data/laura_bassi > results/threshold_detect.md
```

On the cruise, every 10th day is left out (`--skip-every 10`), so that the other 180 of the 200 days are evaluated.

## 7. Inference cost (Table XI)

See [`raspberry_pi_benchmark.md`](raspberry_pi_benchmark.md).

## 8. Supporting analyses

```bash
python3 src/ubx_audit.py         --data data --out results/ubx_audit                       # Section V-A
python3 src/detection_physics.py --cache results/final/cache.pkl > results/detection_physics.md   # Section VI-G
python3 src/memory_history.py    --cache results/final/cache.pkl > results/memory_history.md      # Section VI-G
```

## Where each result comes from

| Result in the paper | Command (section above) | Output |
|---|---|---|
| Table II, identification in the laboratory | 1, 2 (`report`, `indicator`) | `results/{final,routes}/report.md`, `indicator.md` |
| Table III, detection over the air | 6 | `results/jammertest_detect.md`, `results/antarctica_detect.md`, `results/threshold_detect.md` |
| Table IV, static correction per jamming setting | 1 | `results/final/report.md`, `paired_cells.csv` |
| Table V, correction per route | 2 | `results/routes/report.md`, `paired_cells.csv` |
| Table VI, summary and references | 1, 2 | `results/{final,routes}/report.md` |
| Railway accuracy (Section VI-C) | 2 (`rail-report`) | `results/routes/rail.md` |
| New routes (Section VI-D) and Table VII | 3 (`--exp route`) | `results/routes/transfer/transfer.md` |
| Table VIII, jammers left out of training | 3 (`--exp jammer`) | `results/{final,routes}/transfer/transfer.md` |
| Table IX, multi-constellation inputs | 1, 2, 4 | `results/{final,routes,final_gec,routes_gec}/report.md` |
| Table X and Section VI-G, ablation | 5, 8 | `results/{abl,routes_abl}/ablation/ablation*.md` |
| Table XI, inference cost | 7 | `bench_<host>.md` |
| Dataset statistics (Section V-A) | 8 (`ubx_audit.py`) | `results/ubx_audit.md` |
