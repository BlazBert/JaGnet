#!/usr/bin/env python3
"""
Model size, computational cost and inference latency of the evaluated models (paper Table XI), measured on the machine
this runs on, e.g. a Raspberry Pi 5. Models are built exactly as in jagnet.py (two-head versions: correction +
19-class identification; hidden 64; receiver input --rec).

  parameters      trainable parameters
  MFLOP           floating-point operations of the matrix multiplications of one forward pass over one 10-epoch window
                  (torch FlopCounterMode, multiply-add = 2 FLOP; mean over the measured windows, as the satellite count
                  varies). LSTM matrix products are added analytically (2 * 4 * H * (I + H) per step) if the counter misses them.
  last row        JaGNet with GATv2 attention instead of the GraphSAGE mean (ablation variant attention_aggregation_gatv2)
  latency (ms)    wall time of one forward pass over one window (batch 1, torch.inference_mode) after --warmup windows:
                  mean +- SD and 99th percentile over --windows windows

Usage (copy jagnet.py and this file to the device; needs torch, torch_geometric, numpy):
  python bench_pi.py --windows 1000 --threads 4                                     # synthetic windows (8-12 GPS satellites/epoch)
  python bench_pi.py --windows 1000 --threads 4 --cache cache.pkl --route FE_UKC_dynamic   # real windows of one route (all conditions)
  --route Koper,Mrakovica,Nanos,Roznik,Triglav,ULFE --rec none                            # static models on the static locations
Output: the table on stdout and in --out (default bench_<host>.md)
"""
import os, sys, time, math, pickle, socket, platform, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
import jagnet as J


def synthetic_runs(n_runs, T, nsat, rng):
    """Runs with the fields TData needs: 1 Hz epochs, nsat[0]..nsat[1] GPS satellites per epoch (C/N0 20-45 dBHz)."""
    runs = []
    for k in range(n_runs):
        off, satf, sid = [0], [], []
        for _ in range(T):
            prn = rng.choice(np.arange(1, 33), rng.integers(nsat[0], nsat[1] + 1), replace=False)
            for p in prn: satf.append((rng.uniform(20, 45), rng.uniform(0, 360), rng.uniform(5, 90))); sid.append(int(p))
            off.append(len(sid))
        h = np.radians(rng.uniform(0, 360, T))
        runs.append(dict(site='synthetic', cond='NONE', run=k, itow=np.arange(T, dtype=np.int64) * 1000,
                         rec=np.c_[46.05 + 1e-5 * rng.standard_normal(T), 14.5 + 1e-5 * rng.standard_normal(T)],
                         tgt=rng.standard_normal((T, 2)).astype(np.float32), mot=np.c_[rng.uniform(0, 30, T), np.sin(h), np.cos(h)],
                         off=np.array(off, np.int64), satf=np.array(satf, np.float32).reshape(-1, 3), sid=np.array(sid, np.int64)))
    return runs


def lstm_flops_counted():
    from torch.utils.flop_counter import FlopCounterMode
    m = nn.LSTM(8, 8, batch_first=True)
    try:
        with torch.no_grad(), FlopCounterMode(display=False) as fc: m(torch.zeros(1, 3, 8))
        return fc.get_total_flops() > 0
    except Exception:
        return False


def mflop(model, D, g0s, rec, add_lstm):
    """Counted under no_grad: under inference_mode the counter decomposes the LSTM into an MKLDNN kernel that ARM builds lack."""
    from torch.utils.flop_counter import FlopCounterMode
    extra = [0]
    hooks = [m.register_forward_hook(lambda mod, inp, out: extra.__setitem__(0, extra[0] + 2 * 4 * mod.hidden_size *
                                                                            (mod.input_size + mod.hidden_size) * inp[0].shape[0] * inp[0].shape[1]))
             for m in model.modules() if isinstance(m, nn.LSTM)] if add_lstm else []
    tot = []
    try:
        for g0 in g0s:
            extra[0] = 0
            with torch.no_grad(), FlopCounterMode(display=False) as fc: model(D, g0, rec, 'both')
            tot.append(fc.get_total_flops() + extra[0])
    except Exception as e:
        print(f'  ! FLOP count failed ({type(e).__name__}: {str(e)[:80]})'); tot = [float('nan')]
    for h in hooks: h.remove()
    return float(np.mean(tot)) / 1e6


def gat_model(nc, rec):
    J.CFG['conv'] = 'gat'
    try: return J.make_model(nc, rec)
    finally: J.CFG['conv'] = 'sage'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--windows', type=int, default=1000); ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--threads', type=int, default=4, help='torch intra-op threads (Raspberry Pi 5: 4 cores)')
    ap.add_argument('--rec', default='latlon+motion', choices=['latlon+motion', 'latlon', 'none'],
                    help='receiver input of the models (routes: latlon+motion; static: none)')
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--cache', help='cache.pkl of the pipeline (real windows); default: synthetic windows')
    ap.add_argument('--route', default='FE_UKC_dynamic', help='with --cache: route(s) or site(s) whose windows are used, comma list')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', help='result file (default: bench_<hostname>.md)')
    ap.add_argument('--export', help='with --cache: write only the --route runs to this small file (to copy to the device) and exit')
    a = ap.parse_args()
    torch.set_num_threads(a.threads); rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    J.CFG.update(hidden=a.hidden, hist=J.WIN, edges='star', memory='persat', sat_feats='snr,az,el')
    if a.cache:
        runs = [r for r in pickle.load(open(a.cache, 'rb'))['runs'] if r['site'] in a.route.split(',')]
        if not runs: sys.exit(f'no runs of {a.route} in {a.cache}')
        if a.export:
            pickle.dump({'runs': runs}, open(a.export, 'wb'))
            print(f'{len(runs)} recordings of {a.route} -> {a.export} ({os.path.getsize(a.export) / 1e6:.1f} MB)'); return
        src = f'{len(runs)} recordings of {a.route}'
    else:
        runs = synthetic_runs(8, 400, (8, 12), rng); src = 'synthetic, 8-12 GPS satellites per epoch'
    D = J.TData(runs, J.fit_scalers(runs), torch.device('cpu'))
    pick = rng.choice(len(D.g0), size=a.windows + a.warmup, replace=len(D.g0) < a.windows + a.warmup)
    g0s = [D.g0[i:i + 1] for i in pick]
    nsat = np.mean([int(D.OFF[int(g) + J.WIN] - D.OFF[int(g) + J.WIN - 1]) for g in D.g0[pick[:200]]])
    nc = len(J.CLS_FULL); add_lstm = not lstm_flops_counted()
    models = [('JaGNet (proposed)', lambda: J.make_model(nc, a.rec)), ('GCNN', lambda: J.make_baseline('gcnn', a.rec, nc)),
              ('TSMixer', lambda: J.make_baseline('tsmixer', a.rec, nc)), ('Set Transformer', lambda: J.make_baseline('st', a.rec, nc)),
              ('Set Transformer + LSTM', lambda: J.make_baseline('tst', a.rec, nc)),
              ('JaGNet, GATv2 aggregation (ablation)', lambda: gat_model(nc, a.rec))]
    cpu = platform.processor() or platform.machine()
    try:
        cpu = next(l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.lower().startswith(('model name', 'model')))
    except Exception: pass
    lines = [f'# Inference cost on {socket.gethostname()} ({cpu}; {platform.platform()})', '',
             f'torch {torch.__version__}, {a.threads} threads, batch 1, receiver input {a.rec}, two-head models (19 classes), hidden {a.hidden}. '
             f'Windows: {src}; mean {nsat:.1f} satellites at the last epoch. Latency over {a.windows} windows after {a.warmup} warm-up windows.'
             + (' LSTM products added analytically.' if add_lstm else ''), '',
             '| model | parameters | MFLOP | latency mean +- SD (ms) | 99th percentile (ms) |', '|---|---|---|---|---|']
    for label, mk in models:
        model = mk().eval()
        with torch.no_grad(): model(D, g0s[0], a.rec, 'both')                 # materialise lazy layers
        npar = sum(p.numel() for p in model.parameters())
        fl = mflop(model, D, g0s[:100], a.rec, add_lstm)
        with torch.inference_mode():
            for g0 in g0s[:a.warmup]: model(D, g0, a.rec, 'both')
            ts = []
            for g0 in g0s[a.warmup:]:
                t0 = time.perf_counter(); model(D, g0, a.rec, 'both'); ts.append(1000 * (time.perf_counter() - t0))
        ts = np.array(ts)
        lines.append(f'| {label} | {npar:,} | {fl:.2f} | {ts.mean():.2f} +- {ts.std():.2f} | {np.percentile(ts, 99):.2f} |')
        print(lines[-1], flush=True)
    out = a.out or f'bench_{socket.gethostname()}.md'
    open(out, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines[:4]) + f'\n(saved to {out})')


if __name__ == '__main__':
    main()
