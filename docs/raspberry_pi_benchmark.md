# Inference cost on a Raspberry Pi 5 (Table XI)

`src/bench_pi.py` builds the two-head versions of the evaluated models exactly as in `src/jagnet.py` and
measures, without training:

- the number of parameters,
- the MFLOP of one forward pass over one 10-epoch window,
- the latency of one forward pass (batch 1) after a warm-up: mean ± SD and 99th percentile.

The models are JaGNet, the GCNN, TSMixer, the Set Transformer, the Set Transformer + LSTM, and JaGNet with GATv2
attention instead of the mean aggregation.

## 1. Export recorded windows (on the machine with the results)

```bash
python3 src/bench_pi.py --cache results/routes/cache.pkl --route FE_UKC_dynamic --export fe_ukc_runs.pkl
python3 src/bench_pi.py --cache results/final/cache.pkl  --route Koper,Mrakovica,Nanos,Roznik,Triglav,ULFE --export static_runs.pkl
```

## 2. Set up the Raspberry Pi 5

The Pi needs 64-bit Raspberry Pi OS (`uname -m` prints `aarch64`), Python 3.9 to 3.13 and an active cooler.
`vcgencmd get_throttled` should print `throttled=0x0`.

```bash
python3 -m venv ~/jagnet-env && source ~/jagnet-env/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch_geometric "numpy>=2"
```

Copy `src/jagnet.py`, `src/bench_pi.py` and the two exported `.pkl` files into one folder on the Pi.

## 3. Run

Close other programs, then run in that folder:

```bash
python bench_pi.py --windows 1000 --threads 4 --cache fe_ukc_runs.pkl --route FE_UKC_dynamic --out bench_routes.md
python bench_pi.py --windows 1000 --threads 4 --cache static_runs.pkl --route Koper,Mrakovica,Nanos,Roznik,Triglav,ULFE --rec none --out bench_static.md
vcgencmd get_throttled
```

The route models use the receiver inputs of the routes (position, ground speed, sine and cosine of the heading). The
static models (`--rec none`) have no receiver input. Without `--cache`, the benchmark uses synthetic windows with 8 to
12 GPS satellites per epoch.

## Troubleshooting

| Message | Fix |
|---|---|
| `error: externally-managed-environment` | activate the virtual environment first |
| `No module named 'numpy._core'` when loading a `.pkl` | upgrade to numpy 2 (`pip install -U numpy`) |
| `Illegal instruction`, or no torch wheel found | use 64-bit Raspberry Pi OS and a supported Python version |
| `throttled=` other than `0x0` | the CPU was slowed by temperature or power: fit a cooler, use the official 27 W supply and repeat |
