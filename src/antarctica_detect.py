#!/usr/bin/env python3
"""Table III, Laura Bassi cruise: detection by laboratory-trained models on real interference at sea (u-blox M10).

1. Trains the two-head JaGNet of the static scenario (GPS satellites [C/N0, azimuth, elevation], no receiver input) on the
   laboratory recordings of a static cache: repetitions other than the validation repetition for training, the validation
   repetition for early stopping.
2. Converts the cruise feature tables (one row per 1-s snapshot and GPS satellite, 60-s windows labelled rfi /
   thermal_confound / clean) into 60-s runs, i.e. six 10-s windows each, and applies the identification head: a window is
   flagged when the most probable class is a jammed setting.
3. Evaluates on the cruise days other than every --skip-every-th day (the 180 of the 200 days of the paper).

--models: multi = JaGNet, base2_<name> = the two-head baselines gcnn, tsmixer, st, tst. Models and seeds run as parallel
jobs (--workers processes with --threads each). Predictions go to --save, and the summary (antarctica_summary.report) is
printed at the end.

    python3 antarctica_detect.py --cache <static GPS-only cache.pkl> --cruise <cruise folder> \
        --models multi,base2_gcnn,base2_tsmixer,base2_st,base2_tst --seeds 5 --workers 20 --threads 4 --save pred.npz > antarctica_detect.md
"""
import argparse, csv, glob, json, os, sys, time
import multiprocessing as mp
import numpy as np
os.environ.setdefault('POLARS_SKIP_CPU_CHECK', '1')
import polars as pl
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jagnet as J
import torch


def setup(cache, threads):
    folder = os.path.dirname(os.path.abspath(cache))
    cfg = json.load(open(os.path.join(folder, 'config.json'))) if os.path.exists(os.path.join(folder, 'config.json')) else {}
    cfg.update(out=folder, device='cpu', threads=threads, hidden=64, lr=1e-3, wd_cor=1e-2, beta=1e-2, bs_pooled=16,
               bs_eval=512, ep_pooled=60, pat_pooled=6, cor_rec='none', hist=10, edges='star', memory='persat',
               sat_feats='snr,az,el', conv='sage')
    for k, v in dict(bs_cor=1, ep_cor=100, pat_cor=10, val='run', val_run=4, route_split='1,2,3/4/5').items():
        cfg.setdefault(k, v)
    J._init(cfg)
    if J.CACHE.get('mode') == 'route': raise SystemExit('--cache must be a static cache, not a route cache')   # older static caches have no 'mode'
    if J.SAT_DIM != 3: raise SystemExit('--cache must have GPS-only features [C/N0, az, el] (prep --gnss G)')


def window_runs(runs):
    """Run index of every window of TData(runs), in the order of J.infer."""
    return np.array([i for i, r in enumerate(runs) for _ in J.wstarts(len(r['itow']))], int)


def load_cruise(folder, n_clean, seed):
    fs, bad = [], []
    for f in sorted(glob.glob(os.path.join(folder, 'features', '*.features.parquet'))):
        try: pl.read_parquet_schema(f); fs.append(f)
        except Exception: bad.append(os.path.basename(f))                 # e.g. truncated by an interrupted upload
    if bad: print(f'Skipped {len(bad)} unreadable feature tables (re-upload them): {", ".join(bad)}\n')
    if not fs: raise SystemExit(f'no readable feature tables under {folder}/features')
    lab = (pl.scan_parquet(fs).select(['wkey', 'label', 'day']).group_by('wkey')
           .agg(pl.col('label').first(), pl.col('day').first()).collect().sort('wkey'))   # sorted: reproducible sample
    rng = np.random.default_rng(seed)
    keep = lab.filter(pl.col('label').is_in(['rfi', 'thermal_confound']))['wkey'].to_list()
    clean = lab.filter(pl.col('label') == 'clean')['wkey'].to_numpy()
    keep += rng.choice(clean, min(n_clean, len(clean)), replace=False).tolist()
    names = pl.read_parquet_schema(fs[0])
    tgt = ([pl.col('dev_north_m'), pl.col('dev_east_m')] if 'dev_north_m' in names else          # Antarctica-NEW: metres
           [(pl.col('LatDev') / 100).alias('dev_north_m'), (pl.col('LonDev') / 100).alias('dev_east_m')])   # -CORRECTED: centimetres
    cols = [pl.col(c) for c in ('t_ns', 'wkey', 'gnssId', 'svId', 'cno_track', 'elev', 'azim', 'label', 'speed_m_s', 'day')]
    cols += [pl.col('rx_lat').fill_null(0.0), pl.col('rx_lon').fill_null(0.0)] + tgt     # receiver position unused (no receiver input)
    df = (pl.scan_parquet(fs).filter(pl.col('wkey').is_in(keep) & (pl.col('gnssId') == 0)).select(cols).collect()
          .sort(['wkey', 't_ns', 'svId']))
    runs = []
    for (wk,), g in df.group_by(['wkey'], maintain_order=True):
        g = g.filter((pl.col('cno_track') > 0) & (pl.col('svId') >= 1) & (pl.col('svId') <= 32))
        if g.height == 0: continue
        t = g['t_ns'].to_numpy(); off = np.r_[0, np.flatnonzero(np.diff(t)) + 1, len(t)]
        n = len(off) - 1
        if n < J.WIN: continue
        first = off[:-1]
        dn, de = g['dev_north_m'].to_numpy()[first], g['dev_east_m'].to_numpy()[first]
        truth = ~(np.isnan(dn.astype(float)) | np.isnan(de.astype(float)))
        runs.append(dict(site='cruise', jam='NONE', pw='0', run=0, cond='NONE',
                         info=dict(wkey=int(wk), label=g['label'][0], day=g['day'][0], truth=truth),
                         itow=(t[first] // 1_000_000).astype(np.int64), rec=np.c_[g['rx_lat'].to_numpy()[first], g['rx_lon'].to_numpy()[first]],
                         tgt=np.c_[np.nan_to_num(dn.astype(float)), np.nan_to_num(de.astype(float))].astype(np.float32),
                         mot=np.c_[np.nan_to_num(g['speed_m_s'].to_numpy()[first].astype(float)), np.zeros(n), np.ones(n)],
                         off=off.astype(np.int64), satf=np.c_[g['cno_track'].to_numpy(), g['azim'].to_numpy(), g['elev'].to_numpy()].astype(np.float32),
                         sid=g['svId'].to_numpy().astype(np.int64)))
    return runs


NAMES = {'multi': 'JaGNet', 'base2_gcnn': 'GCNN', 'base2_tsmixer': 'TSMixer', 'base2_st': 'Set Transformer',
         'base2_tst': 'Set Transformer + LSTM'}


_W = {}                                                     # per-process state of the job workers


def _init_worker(cache, threads, cruise, n_clean, skip_every, quiet=True):
    if quiet:
        import warnings; warnings.filterwarnings('ignore')
    setup(cache, threads)
    runs = J.CACHE['runs']; vr = J.CFG['val_run']
    _W.update(tr=[r for r in runs if r['run'] != vr], va=[r for r in runs if r['run'] == vr])
    cr = load_cruise(cruise, n_clean, 0) if quiet is False else _silent(load_cruise, cruise, n_clean, 0)
    days = sorted({r['info']['day'] for r in cr}); skip = set(days[::skip_every]) if skip_every > 0 else set()
    _W.update(cruise=cr, skipped=skip, test=[r for r in cr if r['info']['day'] not in skip])


def _silent(f, *args):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()): return f(*args)


def _predict(model, sc, runs):
    R = J.infer('multi', model, sc, runs, 'none', J.CLS_FULL)
    return np.array(J.CLS_FULL)[R[:, 2:].argmax(1)]


def _job(args):
    kind, seed = args
    t0 = time.time(); model, sc, best, ep = J.train(kind, _W['tr'], _W['va'], J.CLS_FULL, seed, 'none')
    return dict(kind=kind, seed=seed, epochs=ep, secs=time.time() - t0, pred=_predict(model, sc, _W['test']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True); ap.add_argument('--cruise', required=True)
    ap.add_argument('--events', help='event table (default: <cruise>/interference_events.csv)')
    ap.add_argument('--models', default='multi', help='comma list: multi (JaGNet), base2_gcnn, base2_tsmixer, base2_st, base2_tst')
    ap.add_argument('--seeds', type=int, default=1); ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1, help='parallel jobs (one model and seed each)')
    ap.add_argument('--threads', type=int, default=8, help='torch threads per job')
    ap.add_argument('--n-clean', type=int, default=5000, help='clean 60-s windows sampled for the false-alarm estimate')
    ap.add_argument('--skip-every', type=int, default=10, help='leave out every k-th cruise day (the paper evaluates the other 180 of '
                    'the 200 days; 0 = all days)')
    ap.add_argument('--save', help='npz with the per-window predictions')
    a = ap.parse_args()
    models = [m for m in a.models.split(',') if m]
    bad = [m for m in models if m not in NAMES]
    if bad: raise SystemExit(f'unknown --models {bad}; use {list(NAMES)}')
    t0 = time.time(); _init_worker(a.cache, a.threads, a.cruise, a.n_clean, a.skip_every, quiet=False)
    tr, va, cruise, test = _W['tr'], _W['va'], _W['cruise'], _W['test']
    ev_path = a.events or os.path.join(a.cruise, 'interference_events.csv')
    events = list(csv.DictReader(open(ev_path))) if os.path.exists(ev_path) else []
    print('# Identification trained in the laboratory, tested on the Laura Bassi cruise\n')
    print(f"Training: {a.cache} ({len(tr)} recordings, sites {sorted({r['site'] for r in tr})}), validation repetition {J.CFG['val_run']} "
          f"({len(va)} recordings). Cruise: {len(cruise)} 60-s windows ({sum(r['info']['label'] == 'rfi' for r in cruise)} interference, "
          f"{sum(r['info']['label'] == 'thermal_confound' for r in cruise)} thermal, {sum(r['info']['label'] == 'clean' for r in cruise)} clean "
          f"sampled), loaded in {time.time() - t0:.0f} s. Test: {len(test)} windows of the days other than every {a.skip_every}th day "
          f"({len(_W['skipped'])} days left out).\n")
    lab_c = np.concatenate([r['satf'][:, 0] for r in tr if r['cond'] == 'NONE'])
    cr_c = np.concatenate([r['satf'][:, 0] for r in cruise if r['info']['label'] == 'clean'])
    print(f'Clean C/N0 (dB-Hz): laboratory {lab_c.mean():.1f} ± {lab_c.std():.1f}; cruise {cr_c.mean():.1f} ± {cr_c.std():.1f}.\n')
    jobs = [(k, s) for k in models for s in range(a.seed_start, a.seed_start + a.seeds)]
    t0 = time.time()
    if a.workers > 1:
        with mp.get_context('spawn').Pool(min(a.workers, len(jobs)), initializer=_init_worker,
                                          initargs=(a.cache, a.threads, a.cruise, a.n_clean, a.skip_every)) as pool:
            res = pool.map(_job, jobs, chunksize=1)
    else: res = [_job(j) for j in jobs]
    print(f'{len(jobs)} jobs in {time.time() - t0:.0f} s.\n')
    saved = {f"{r['kind']}_s{r['seed']}_pred": r['pred'] for r in res}
    base = dict(wkey=np.array([r['info']['wkey'] for r in test]), label=np.array([r['info']['label'] for r in test]), win_run=window_runs(test))
    if a.save: np.savez_compressed(a.save, **base, **saved)
    import antarctica_summary as S
    bases, preds = S.collect_dicts([(base, saved)])
    S.report(bases, preds, events)


if __name__ == '__main__':
    main()
