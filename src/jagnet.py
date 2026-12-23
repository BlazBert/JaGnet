#!/usr/bin/env python3
"""
JaGNet: detection, identification and position error correction of GNSS jamming with deep temporal graphs.

Self-contained pipeline of the paper: UBX parsing, graph construction, the model, the baselines, training, evaluation,
ablation, transfer experiments and reports.

JaGNet is one heterogeneous graph convolutional LSTM layer (GraphSAGE mean aggregation) over star graphs of the receiver
and its satellites, with a memory per satellite that is frozen while the satellite is absent, dropout 0.1 and two linear
heads on the final state of the receiver: identification (no jamming or one of 18 settings, CW / 3CW / FM at -45 to
-70 dBm) and correction (2-D deviation of the reported position). The correction is applied only to windows that the
identification head classifies as jammed.

Settings of the paper:
  satellite nodes      [C/N0, azimuth, elevation] of the GPS satellites (--gnss G)
  receiver input       none at the static locations (--cor-rec none), [Lat, Lon, ground speed, sin and cos of the
                       heading] on the routes (--cor-rec latlon+motion)
  windows              1 Hz, window = stride = 10 epochs, target = reported minus true position
  model                hidden size 64
  training             z-score normalisation fitted on the training recordings of each fold, Adam (learning rate 1e-3,
                       weight decay 1e-2), SmoothL1 (beta 1e-2) on the jammed windows plus cross-entropy on all windows,
                       mini-batches of 16 (--bs-pooled 16), at most 60 epochs, early stopping (patience 6) on the
                       validation recordings, ten seeds (--seeds 10)

Models (run --models, by prefix):
  multi                JaGNet with both heads (the proposed model)
  pooled               JaGNet without the identification head
  cor_<setting>        JaGNet correction head trained on one jamming setting (oracle with the true setting, Table VI)
  base2_<name>         baselines with both heads, trained and gated like multi: gcnn (GCNN), tsmixer (TSMixer),
                       st (Set Transformer), tst (Set Transformer + LSTM)

The report gives the identification (Table II), the MAE per jamming setting (Table IV) and per held-out location or
route (Table V), and the summary with the references (Table VI), with paired per-recording comparisons.

Requirements: python >= 3.9, torch, torch_geometric, numpy, scipy. The heterogeneous graph LSTM is included below
(adapted from PyTorch Geometric Temporal, MIT licence), so torch_geometric_temporal and torch_sparse are not needed.

Data layout (data/README.md): <data-root>/**/<Site>_static_<lon>_E__<lat>_N/{NONE,CW,3CW,FM}/*.ubx (+ *.meta.json) for
the static locations, <data-root>/**/<Route>/{NONE,CW,3CW,FM}/*.ubx with the truth trajectory <Route>.nmea for the routes.
The truth position of a static location is parsed from its folder name (override: --sites-json).

Usage (from the repository root, docs/reproduce.md lists the commands of every table):
  python3 src/jagnet.py prep   --data-root data --out results/final
  python3 src/jagnet.py run    --out results/final --device cpu --workers 32 --seeds 10 --cor-rec none --bs-pooled 16
  python3 src/jagnet.py report --out results/final
Runs are resumable (finished jobs in <out>/jobs/ are skipped), and several processes can share one output folder.
Other commands: selftest (checks that the batched forward equals the per-window forward), indicator (the receiver's own
interference monitor), ablation and ablation-report (Table X), transfer and transfer-report (new routes and calibration,
Table VII, and jammer type or power left out of training, Table VIII), rail-report (railway accuracy, Section VI-C).
"""
import os, sys, re, json, glob, math, time, zlib, copy, struct, pickle, random, argparse, fnmatch, socket, warnings
import numpy as np
from collections import defaultdict, Counter
warnings.filterwarnings('ignore', message=r'.*torch\.jit\.script', category=FutureWarning)

WIN = 10
JAMS = ['CW', '3CW', 'FM']
PWRS = ['-45', '-50', '-55', '-60', '-65', '-70']
CONDS = [j + p for j in JAMS for p in PWRS]
CLS_FULL = ['NONE'] + CONDS
MPD = 111320.0
NSAT = 250
SAT_DIM, NSLOT = 3, 32      # satellite feature width, TSMixer satellite slots; set from the cache in _init
SYS_ORDER = 'GECRJS'        # order of the constellation one-hot (prep --sat-extra sys)
GNSS_ID = {0: 'G', 1: 'S', 2: 'E', 3: 'C', 5: 'J', 6: 'R'}
META = (['receiver', 'satellite'], [('receiver', 'to', 'satellite'), ('satellite', 'rev_to', 'receiver')])
MODELS = ['multi', 'pooled'] + ['cor_' + c for c in CONDS] + ['base2_gcnn', 'base2_tsmixer', 'base2_st', 'base2_tst']


def canon(sys_, sv):
    """Unique satellite id per constellation (for the per-satellite memory)."""
    if sys_ == 'G' and 1 <= sv <= 32: return sv
    if sys_ == 'E' and 1 <= sv <= 36: return 40 + sv
    if sys_ == 'C' and 1 <= sv <= 63: return 80 + sv
    if sys_ == 'R' and 1 <= sv <= 32: return 150 + sv
    if sys_ == 'S' and 120 <= sv <= 158: return 190 + (sv - 120)
    if sys_ == 'J' and 1 <= sv <= 10: return 235 + sv
    return -1


# ===================================================================================== UBX parsing
def iter_ubx(data):
    i, n = 0, len(data)
    while i < n - 8:
        if data[i] == 0xB5 and data[i + 1] == 0x62:
            ln = data[i + 4] | (data[i + 5] << 8)
            end = i + 6 + ln
            if end + 2 <= n:
                body = np.frombuffer(data, np.uint8, count=4 + ln, offset=i + 2).astype(np.int64)
                ca = int(body.sum()) & 0xFF; cb = int(np.cumsum(body).sum()) & 0xFF
                if ca == data[end] and cb == data[end + 1]:
                    yield data[i + 2], data[i + 3], data[i + 6:end]
                    i = end + 2; continue
        i += 1


def parse_ubx(path):
    """pvt[iTOW] = (fixType, lat, lon, gSpeed m/s, headMot deg);  sat[iTOW] = [(sys, svId, cno, elev, azim, used), ...]
    used = NAV-SAT flags bit 3 (svUsed: the satellite is used in the navigation solution; NMEA equivalent: GSA)."""
    data = open(path, 'rb').read(); pvt, sat = {}, {}
    for cls, mid, p in iter_ubx(data):
        if cls == 0x01 and mid == 0x07 and len(p) >= 92:
            t = struct.unpack_from('<I', p, 0)[0]
            pvt[t] = (p[20], struct.unpack_from('<i', p, 28)[0] * 1e-7, struct.unpack_from('<i', p, 24)[0] * 1e-7,
                      struct.unpack_from('<i', p, 60)[0] * 1e-3, struct.unpack_from('<i', p, 64)[0] * 1e-5)
        elif cls == 0x01 and mid == 0x35 and len(p) >= 8:
            t = struct.unpack_from('<I', p, 0)[0]; ss = []
            for k in range(p[5]):
                o = 8 + 12 * k
                if o + 12 > len(p): break
                ss.append((GNSS_ID.get(p[o], '?'), p[o + 1], p[o + 2], struct.unpack_from('<b', p, o + 3)[0],
                           struct.unpack_from('<h', p, o + 4)[0], (struct.unpack_from('<I', p, o + 8)[0] >> 3) & 1))
            sat[t] = ss
    return pvt, sat


# ===================================================================================== data preparation
COORD = re.compile(r'(\d+)_(\d+)_?([NSEW])(?![A-Za-z])')


def site_truth(folder):
    lat = lon = None
    for a, b, h in COORD.findall(folder):
        v = float(f'{a}.{b}')
        if h in 'NS': lat = v if h == 'N' else -v
        else: lon = v if h == 'E' else -v
    return lat, lon


def norm_jam(x): return str(x or '').strip().upper().replace('CW3', '3CW').replace('3XCW', '3CW')


def read_truth(path):
    """Scenario trajectory (NMEA GGA, UTC) -> sorted arrays (time of day s, lat, lon)."""
    T, LA, LO = [], [], []
    for ln in open(path, errors='ignore'):
        p = ln.strip().split(',')
        if not p[0].endswith('GGA') or len(p) < 6 or not p[1] or not p[2] or not p[4]: continue
        try:
            t = int(p[1][:2]) * 3600 + int(p[1][2:4]) * 60 + float(p[1][4:])
            la = (int(p[2][:2]) + float(p[2][2:]) / 60) * (1 if p[3] == 'N' else -1)
            lo = (int(p[4][:3]) + float(p[4][3:]) / 60) * (1 if p[5] == 'E' else -1)
        except ValueError: continue
        T.append(t); LA.append(la); LO.append(lo)
    o = np.argsort(T, kind='stable'); T, LA, LO = np.array(T)[o], np.array(LA)[o], np.array(LO)[o]
    keep = np.r_[True, np.diff(T) > 0]
    return T[keep], LA[keep], LO[keep]


def find_recordings(site_dir):
    out = []
    for d, subs, files in os.walk(site_dir, followlinks=True):
        subs[:] = [x for x in subs if not x.startswith('_')]          # e.g. _anomaly = replaced recordings, not used
        out += [os.path.join(d, f) for f in files if f.lower().endswith('.ubx')]
    return sorted(out)


def build_run(task):
    path, site, site_dir, truth, gnss, labels = task[:6]      # truth: ('fixed', lat, lon) | ('traj', T, LA, LO, leap, jammer_on)
    extra = task[6] if len(task) > 6 else ''                   # prep --sat-extra: 'sys' and/or 'used'
    base = set(task[7]) if len(task) > 7 and task[7] else set(gnss)   # prep --epoch-gnss: an epoch needs one of these
    sysl = [c for c in SYS_ORDER if c in gnss]
    nx = (len(sysl) if 'sys' in extra else 0) + (1 if 'used' in extra else 0)
    xf = lambda s: ((tuple(float(s[0] == c) for c in sysl) if 'sys' in extra else ()) + ((float(s[5]),) if 'used' in extra else ()))
    rel = os.path.relpath(path, site_dir).split(os.sep)
    fj = norm_jam(rel[0]) if len(rel) > 1 else ''
    if fj not in ('NONE', 'CW', '3CW', 'FM'):
        m = re.search(r'_(NONE|3CW|CW3|CW|FM)_pwr', os.path.basename(path), re.I); fj = norm_jam(m.group(1)) if m else fj
    m = re.search(r'_pwr(-?\d+)dBm', os.path.basename(path)); fpw = m.group(1) if m else '0'
    m = re.search(r'_run(\d+)', os.path.basename(path)); run = int(m.group(1)) if m else 0
    meta, mp = {}, os.path.splitext(path)[0] + '.meta.json'
    if os.path.exists(mp):
        try: meta = json.load(open(mp))
        except Exception: meta = {}
    on = meta.get('jammer_on_itow_ms')
    mj = norm_jam(meta.get('jammer_type')) or None
    mpw = meta.get('jammer_power_dbm'); mpw = None if mpw is None else str(int(round(float(mpw))))
    jam, pw = (mj or fj, mpw if (mpw is not None and (mj or fj) != 'NONE') else fpw) if labels == 'meta' else (fj, fpw)
    mismatch = bool((mj and mj != fj) or (fj != 'NONE' and mj != 'NONE' and mpw is not None and mpw != fpw))
    info = dict(file=os.path.basename(path), folder_label=fj + ('' if fj == 'NONE' else fpw),
                meta_label=None if mj is None else mj + ('' if mj == 'NONE' or mpw is None else mpw),
                result=meta.get('result'), relabeled=meta.get('relabeled'), mismatch=mismatch)
    if jam != 'NONE' and jam + pw not in CONDS: return None, f'skip {os.path.basename(path)} (setting {jam}{pw} not in grid)'
    if jam == 'NONE': on = truth[5] if truth[0] == 'traj' else None   # routes: clean runs start at the route's jammer-on time
    try: pvt, sat = parse_ubx(path)
    except Exception as e: return None, f'parse error {os.path.basename(path)}: {e}'
    itow, rec, tgt, off, satf, sid, mot = [], [], [], [0], [], [], []
    for t in sorted(sat):
        if t % 1000 or t not in pvt or pvt[t][0] not in (3, 4): continue  # ~1 Hz, 3D fixes only
        if on is not None and t < on: continue                            # jammer-on window
        g = [(s, canon(s[0], s[1])) for s in sat[t] if s[0] in gnss and s[2] > 0]
        g = [(s, c) for s, c in g if c >= 0]
        if not any(s[0] in base for s, _ in g): continue                  # same epochs as a run with --gnss <base>
        _, lat, lon, spd, hd = pvt[t]
        if truth[0] == 'fixed': la0, lo0 = truth[1], truth[2]
        else:
            TT, LA, LO, leap = truth[1:5]; tod = (t / 1000.0 - leap) % 86400
            if tod < TT[0] or tod > TT[-1]: continue                      # outside the scenario trajectory
            la0, lo0 = float(np.interp(tod, TT, LA)), float(np.interp(tod, TT, LO))
        itow.append(t); rec.append((lat, lon)); mot.append((spd, math.sin(math.radians(hd)), math.cos(math.radians(hd))))
        tgt.append(((lat - la0) * MPD, (lon - lo0) * MPD * math.cos(math.radians(la0))))
        for s, c in g: satf.append((s[2], s[4], s[3]) + xf(s)); sid.append(c)    # [SNR, azimuth, elevation] (+ constellation, used)
        off.append(len(sid))
    if len(itow) < WIN: return None, f'drop {os.path.basename(path)}: only {len(itow)} usable epochs'
    tgt = np.array(tgt, np.float32)
    med = float(np.median(np.hypot(tgt[:, 0], tgt[:, 1])))
    if med > 1000: return None, f'drop {os.path.basename(path)}: median position {med / 1000:.1f} km from the truth (wrong scenario loaded or truth misaligned?)'
    note = None if on is not None or jam == 'NONE' else f'note {os.path.basename(path)}: no jammer_on_itow_ms, using whole run'
    r = dict(site=site, jam=jam, pw=pw, run=run, cond='NONE' if jam == 'NONE' else jam + pw, info=info,
             itow=np.array(itow, np.int64), rec=np.array(rec, np.float64), tgt=tgt, mot=np.array(mot, np.float64),
             off=np.array(off, np.int64), satf=np.array(satf, np.float32).reshape(-1, 3 + nx), sid=np.array(sid, np.int64))
    return r, note


def find_truth(root, route, override):
    """<route>.nmea anywhere under root (prefer a 'scenarios' folder); --truth-json overrides."""
    if route in override: return override[route]
    hits = sorted(glob.glob(os.path.join(glob.escape(root), '**', route + '.nmea'), recursive=True))
    hits.sort(key=lambda h: (0 if f'{os.sep}scenarios{os.sep}' in h else 1, h))
    return hits[0] if hits else None


def estimate_offset(files, T, LA, LO):
    """Time-base offset dt (s) with truth_time = receiver GPS time of day + dt, from clean runs: nearest truth point
    in space for moving epochs -> median time difference (coarse), then a 0.01 s search minimising the mean distance."""
    P = []
    for f in files:
        try: pvt, _ = parse_ubx(f)
        except Exception: continue
        P += [((t / 1000.0) % 86400, v[1], v[2]) for t, v in pvt.items() if t % 1000 == 0 and v[0] in (3, 4) and v[3] > 3.0]
    if len(P) < 20: return None, None, None
    P = np.array(P)
    if len(P) > 1500: P = P[np.random.default_rng(0).choice(len(P), 1500, replace=False)]
    la0, lo0 = float(np.mean(LA)), float(np.mean(LO)); cl = math.cos(math.radians(la0))
    TN, TE = (LA - la0) * MPD, (LO - lo0) * MPD * cl; RN, RE = (P[:, 1] - la0) * MPD, (P[:, 2] - lo0) * MPD * cl
    sub = slice(None, None, max(1, len(T) // 4000)); tn, te, tt = TN[sub], TE[sub], T[sub]
    dts = np.concatenate([tt[((RN[k:k + 200, None] - tn) ** 2 + (RE[k:k + 200, None] - te) ** 2).argmin(1)] - P[k:k + 200, 0]
                          for k in range(0, len(P), 200)])
    dts = (dts + 43200) % 86400 - 43200
    coarse = float(np.median(dts)); spread = float(np.median(np.abs(dts - coarse)))
    def cost(dt):
        tod = (P[:, 0] + dt) % 86400; ok = (tod >= T[0]) & (tod <= T[-1])
        if ok.sum() < 20: return np.inf
        return float(np.mean(np.hypot((P[ok, 1] - np.interp(tod[ok], T, LA)) * MPD, (P[ok, 2] - np.interp(tod[ok], T, LO)) * MPD * cl)))
    grid = coarse + np.arange(-3, 3.001, 0.01); costs = [cost(g) for g in grid]
    return float(grid[int(np.argmin(costs))]), coarse, spread


def prep_routes(a):
    import multiprocessing as mp
    pats = [x for x in a.route_glob.split(',') if x]
    tov = json.load(open(a.truth_json)) if a.truth_json else {}
    cands = defaultdict(list)
    for d, subs, files in os.walk(a.data_root, followlinks=True):
        name = os.path.basename(d)
        if any(fnmatch.fnmatch(name, pt) for pt in pats):
            n = len(find_recordings(d))
            if n: cands[name].append((n, d))
            subs[:] = []
    sites, truth = {}, {}
    for name in sorted(cands):
        d = max(cands[name])[1]; tp = find_truth(a.truth_root or a.data_root, name, tov)
        if not tp: print(f'  ! no truth trajectory {name}.nmea found -> skipped (use --truth-root or --truth-json)'); continue
        T, LA, LO = read_truth(tp)
        if len(T) < 10: print(f'  ! truth file {tp} has no usable GGA lines -> skipped'); continue
        files = find_recordings(d)
        is_clean = lambda f: '_NONE_' in os.path.basename(f) or f'{os.sep}NONE{os.sep}' in f
        clean = [f for f in files if is_clean(f)] or files[:5]
        ons = []
        for f in files:
            if is_clean(f): continue
            try: v = json.load(open(os.path.splitext(f)[0] + '.meta.json')).get('jammer_on_itow_ms')
            except Exception: v = None
            if v is not None: ons.append(int(v))
        on = int(np.median(ons)) if ons else None
        fine, coarse, spread = estimate_offset(clean, T, LA, LO)       # truth time base, rounded to whole seconds
        if fine is None: dt = -a.leap; how = f'could not estimate (too few moving clean epochs) -> GPS-UTC {a.leap} s'
        else:
            dt = round(fine)
            how = f'used {dt:+.2f} s (best fit {fine:+.2f} s, nearest-point median {coarse:+.1f} s, spread {spread:.1f} s)'
        sites[name] = (d, None, None); truth[name] = (tp, T, LA, LO, -dt, on)
        when = (f'{(on / 1000.0 + dt) % 86400 - T[0]:.0f} s into the trajectory (spread over {len(ons)} jammed runs {(max(ons) - min(ons)) / 1000:.1f} s); '
                'no-jamming runs are cut at the same time') if on is not None else 'no jammer_on_itow_ms in meta.json -> whole runs'
        print(f'  route {name:32s} <- {d}' +
              f'\n        truth {tp}  ({len(T)} points, {T[-1] - T[0]:.0f} s)\n        time offset truth - receiver GPS time: {how}'
              f'\n        jammer on {when}')
    if not sites: sys.exit(f'no route folders matching {a.route_glob!r} with .ubx recordings and a truth trajectory under {a.data_root!r}')
    tasks = [(f, s, d, ('traj',) + truth[s][1:6], set(a.gnss), a.labels, a.sat_extra, a.epoch_gnss)
             for s, (d, _, _) in sites.items() for f in find_recordings(d)]
    with mp.get_context('spawn').Pool(a.workers or os.cpu_count()) as p:
        res = p.map(build_run, tasks, chunksize=4)
    runs = [r for r, _ in res if r]
    for _, msg in res:
        if msg: print('  ' + msg)
    os.makedirs(a.out, exist_ok=True)
    pickle.dump({'sites': sites, 'runs': runs, 'gnss': a.gnss, 'sat_extra': a.sat_extra, 'epoch_gnss': a.epoch_gnss, 'mode': 'route', 'leap': {k: v[4] for k, v in truth.items()},
                 'truth': {k: v[0] for k, v in truth.items()}, 'jam_on': {k: v[5] for k, v in truth.items()},
                 'none_window': 'jammer-on'}, open(os.path.join(a.out, 'cache.pkl'), 'wb'))
    print(f'\n{len(runs)} runs kept of {len(tasks)} files, constellations {a.gnss}')
    print(f"  {'route':32s} runs  NONE  CW  3CW  FM | error vs truth (cm): no jamming | FM-70 | all jammed | GPS sats tracked: no jamming | FM-70")
    for s in sites:
        rs = [r for r in runs if r['site'] == s]; c = Counter(r['jam'] for r in rs)
        e = lambda rr: 100 * np.mean(np.hypot(*np.vstack([r['tgt'] for r in rr]).T)) if rr else float('nan')
        ns = lambda rr: np.mean(np.concatenate([np.diff(r['off']) for r in rr])) if rr else float('nan')
        cl, fm = [r for r in rs if r['cond'] == 'NONE'], [r for r in rs if r['cond'] == 'FM-70']
        print(f"  {s:32s} {len(rs):4d}  {c['NONE']:4d} {c['CW']:3d} {c['3CW']:4d} {c['FM']:3d} |"
              f" {e(cl):20.0f} | {e(fm):5.0f} | {e([r for r in rs if r['cond'] != 'NONE']):10.0f} | {ns(cl):26.1f} | {ns(fm):5.1f}")
    mm = [r['info'] for r in runs if r['info']['mismatch']]
    print(f"labels used: {a.labels} | folder/filename vs meta.json disagree in {len(mm)} kept runs")
    for i in mm[:10]: print(f"    {i['file']}: folder/file {i['folder_label']} vs meta {i['meta_label']} (relabeled={i['relabeled']})")
    missing = [(s, c) for s in sites for c in CLS_FULL if not any(r['site'] == s and r['cond'] == c for r in runs)]
    if missing: print(f'  ! missing route/setting combinations: {missing[:12]}{" ..." if len(missing) > 12 else ""}')


def prep(a):
    import multiprocessing as mp
    if a.mode == 'route': return prep_routes(a)
    override = json.load(open(a.sites_json)) if a.sites_json else {}
    if not os.path.isdir(a.data_root): sys.exit(f'--data-root does not exist or is not a folder: {a.data_root!r}')
    cands, empty = defaultdict(list), []
    for d, subs, files in os.walk(a.data_root, followlinks=True):
        name = os.path.basename(d)
        if fnmatch.fnmatch(name, a.site_glob):
            n = len(find_recordings(d))
            if n: cands[name].append((n, d))
            else: empty.append(d)
            subs[:] = []                                                  # do not descend into a site folder
    if not cands:
        print(f'no site folder matching {a.site_glob!r} with .ubx recordings under {a.data_root!r}')
        top = sorted(os.listdir(a.data_root))[:25]
        print('  first entries of --data-root:', [t + (' -> symlink' if os.path.islink(os.path.join(a.data_root, t)) else '') for t in top])
        for d in empty[:3]:
            ext = Counter(os.path.splitext(f)[1].lower() or '(none)' for _, _, fs in os.walk(d, followlinks=True) for f in fs)
            print(f'  matched but no .ubx inside: {d}  | file types inside: {dict(ext.most_common(6))} | entries: {sorted(os.listdir(d))[:8]}')
    sites = {}
    for name in sorted(cands):
        if len(cands[name]) > 1: print(f'  ! {name} found {len(cands[name])}x, using the one with most .ubx files')
        d = max(cands[name])[1]
        lat, lon = override.get(name, site_truth(name))
        if lat is None or lon is None:
            print(f'  ! cannot parse truth from "{name}" -> skipped (add it to --sites-json)'); continue
        sites[name.split('_static')[0]] = (d, lat, lon)
    if len(sites) < 2: sys.exit(f'need >= 2 static sites under {a.data_root} matching {a.site_glob}, found {len(sites)}')
    for s, (d, lat, lon) in sites.items(): print(f'  site {s:10s} <- {d}')
    tasks = [(f, s, d, ('fixed', lat, lon), set(a.gnss), a.labels, a.sat_extra, a.epoch_gnss) for s, (d, lat, lon) in sites.items() for f in find_recordings(d)]
    with mp.get_context('spawn').Pool(a.workers or os.cpu_count()) as p:
        res = p.map(build_run, tasks, chunksize=4)
    runs = [r for r, _ in res if r]
    for _, msg in res:
        if msg: print('  ' + msg)
    os.makedirs(a.out, exist_ok=True)
    pickle.dump({'sites': sites, 'runs': runs, 'gnss': a.gnss, 'sat_extra': a.sat_extra, 'epoch_gnss': a.epoch_gnss, 'mode': 'static'}, open(os.path.join(a.out, 'cache.pkl'), 'wb'))
    print(f'\n{len(runs)} runs kept of {len(tasks)} files, constellations {a.gnss}')
    print(f"  {'site':10s} {'lat':>10s} {'lon':>10s}  runs  NONE  CW  3CW  FM | no-jamming offset vs truth (N, E) |offset|")
    for s, (d, lat, lon) in sites.items():
        rs = [r for r in runs if r['site'] == s]; c = Counter(r['jam'] for r in rs)
        cl = [r['tgt'] for r in rs if r['cond'] == 'NONE']
        o = np.vstack(cl).mean(0) if cl else np.array([np.nan, np.nan])
        print(f"  {s:10s} {lat:10.6f} {lon:10.6f}  {len(rs):4d}  {c['NONE']:4d} {c['CW']:3d} {c['3CW']:4d} {c['FM']:3d} |"
              f" ({100 * o[0]:+6.0f}, {100 * o[1]:+6.0f}) cm  {100 * math.hypot(*o):5.0f} cm")
    mm = [r['info'] for r in runs if r['info']['mismatch']]
    print(f"\nlabels used: {a.labels} | folder/filename vs meta.json disagree in {len(mm)} kept runs"
          + (f" (relabeled flag set in {sum(bool(i['relabeled']) for i in mm)})" if mm else ''))
    for i in mm[:10]: print(f"    {i['file']}: folder/file {i['folder_label']} vs meta {i['meta_label']} (relabeled={i['relabeled']})")
    rl = sum(bool(r['info']['relabeled']) for r in runs)
    print(f"meta 'result' per site (relabeled flag set in {rl} kept runs):")
    for s in sites: print(f"    {s:10s} {dict(Counter(str(r['info']['result']) for r in runs if r['site'] == s))}")
    missing = [(s, c) for s in sites for c in CLS_FULL if not any(r['site'] == s and r['cond'] == c for r in runs)]
    if missing: print(f'  ! missing site/setting combinations: {missing[:12]}{" ..." if len(missing) > 12 else ""}')


# ===================================================================================== model (torch)
import torch
import torch.nn as nn
from torch.nn import Parameter
from torch_geometric.nn import HeteroConv, SAGEConv
from torch_geometric.nn.inits import glorot


class AttnConv(nn.Module):
    """Ablation 'attention aggregation': GATv2 attention (Brody et al. 2022) in place of GraphSAGE's mean, with the same root
    term, so only the aggregation changes:  SAGEConv  out_i = W_l mean_j h_j + b + W_r h_i;
    AttnConv  out_i = sum_j alpha_ij W h_j + b + W_r h_i,  alpha_ij = softmax_j(a^T LeakyReLU(W h_j + W h_i)), W shared
    between source and target (share_weights) to keep the parameter count of SAGEConv (+128 per convolution).
    The root term carries the node's own previous hidden state into its gates, as in the SAGE version."""
    def __init__(self, out_channels, bias=True):
        super().__init__()
        from torch_geometric.nn import GATv2Conv
        from torch_geometric.nn.dense.linear import Linear as PygLinear
        self.att = GATv2Conv((-1, -1), out_channels, heads=1, add_self_loops=False, bias=bias, share_weights=True)
        self.root = PygLinear(-1, out_channels, bias=False)

    def forward(self, x, edge_index):
        return self.att(x, edge_index) + self.root(x[1] if isinstance(x, tuple) else x)


class HeteroGCLSTM(nn.Module):
    """Vendored verbatim (logic) from PyTorch Geometric Temporal, torch_geometric_temporal/nn/hetero/heterogclstm.py
    (MIT licence, see THIRD_PARTY_NOTICES.md). Parameter/module names are identical, so state_dicts are interchangeable with the original.
    conv='gat' (ablation only): AttnConv instead of SAGEConv in the four gates."""

    def __init__(self, in_channels_dict, out_channels, metadata, bias=True, conv='sage'):
        super().__init__()
        self.in_channels_dict, self.out_channels, self.metadata, self.bias = in_channels_dict, out_channels, metadata, bias
        mk = (lambda: SAGEConv(in_channels=(-1, -1), out_channels=out_channels, bias=bias)) if conv == 'sage' else \
             (lambda: AttnConv(out_channels, bias))
        for g in 'ifco':
            setattr(self, f'conv_{g}', HeteroConv({et: mk() for et in metadata[1]}))
            setattr(self, f'W_{g}', nn.ParameterDict({nt: Parameter(torch.Tensor(ci, out_channels)) for nt, ci in in_channels_dict.items()}))
            setattr(self, f'b_{g}', nn.ParameterDict({nt: Parameter(torch.Tensor(1, out_channels)) for nt in in_channels_dict}))
        for g in 'ifco':
            for k in getattr(self, f'W_{g}'): glorot(getattr(self, f'W_{g}')[k])
        for g in 'ifco':
            for k in getattr(self, f'b_{g}'): glorot(getattr(self, f'b_{g}')[k])

    def _gate(self, g, x_dict, ei, h_dict, act):
        W, b, conv = getattr(self, f'W_{g}'), getattr(self, f'b_{g}'), getattr(self, f'conv_{g}')
        out = {nt: torch.matmul(X, W[nt]) for nt, X in x_dict.items()}
        cv = conv(h_dict, ei)
        return {nt: act(o + (cv[nt] if nt in cv else 0.0) + b[nt]) for nt, o in out.items()}

    def forward(self, x_dict, edge_index_dict, h_dict, c_dict):
        i = self._gate('i', x_dict, edge_index_dict, h_dict, torch.sigmoid)
        f = self._gate('f', x_dict, edge_index_dict, h_dict, torch.sigmoid)
        t = self._gate('c', x_dict, edge_index_dict, h_dict, torch.tanh)
        c = {nt: f[nt] * C + i[nt] * t[nt] for nt, C in c_dict.items()}
        o = self._gate('o', x_dict, edge_index_dict, h_dict, torch.sigmoid)
        h = {nt: o[nt] * torch.tanh(C) for nt, C in c.items()}
        return h, c


class JaGNet(nn.Module):
    """JaGNet with a batched forward over windows: per window it computes exactly what a per-window loop computes
    (separate receiver state, per-satellite memory frozen while absent), which selftest checks."""

    def __init__(self, hidden, n_classes=0, dropout=0.1, nsat=NSAT, edges='star', memory='persat', hist=WIN, sat_feats='snr,az,el', rec_dim=2,
                 conv='sage', pool=False, mesh_rec=False):
        super().__init__()
        self.hidden_dim, self.nsat, self.edges, self.memory, self.hist = hidden, nsat, edges, memory, hist
        self.pool, self.mesh_rec = pool, mesh_rec                           # ablation options, see encode()
        f = sat_feats.split(',') if sat_feats else []
        self.register_buffer('sat_mask', torch.tensor([float('snr' in f), float('az' in f), float('el' in f)] + [1.0] * (SAT_DIM - 3)),
                             persistent=False)
        link = ('satellite', 'link', 'satellite')
        meta = {'star': META, 'none': META, 'sat2rec': (['receiver', 'satellite'], [('satellite', 'rev_to', 'receiver')]),
                'star+mesh': (['receiver', 'satellite'], META[1] + [link]), 'mesh': (['satellite'], [link])}[edges]
        self.rec_dim = rec_dim                                          # receiver input width without the pooled satellite features
        if edges == 'mesh': inch = {'satellite': SAT_DIM + (rec_dim if mesh_rec else 0)}
        else: inch = {'receiver': rec_dim + ((SAT_DIM + 1) if pool else 0), 'satellite': SAT_DIM}
        self.gclstm = HeteroGCLSTM(inch, hidden, meta, conv=conv)
        self.dropout = nn.Dropout(dropout)
        self.linear_out = nn.Linear(hidden, 2)
        if n_classes: self.clf = nn.Linear(hidden, n_classes)

    def encode(self, D, g0, rec='latlon'):
        """rec: 'latlon' = z-scored reported [Lat, Lon]; 'none' = no receiver input (paper, static locations);
        'latlon+motion' = [Lat, Lon, ground speed, sin(heading), cos(heading)] (paper, routes); 'motion' = the same with
        Lat/Lon zeroed.
        Ablation options (constructor): edges star | none | sat2rec | star+mesh | mesh (no receiver node, readout = mean
        of the satellites); memory persat (frozen while absent, paper) | cold (reset when absent) | shared (one state
        for the whole constellation); hist = number of epochs read, ending at the target epoch.
        Ablation options that keep the inputs of the proposed model:
        pool = no message passing: with edges='none', the receiver input is extended by the mean satellite features of the
          epoch and the number of satellites / NSAT, so the receiver's recurrence sees the satellites without a graph.
        mesh_rec = satellite mesh without a receiver node whose satellite inputs include the receiver input."""
        B, H, dev = g0.shape[0], self.hidden_dim, g0.device
        hr = torch.zeros(B, H, device=dev); cr = torch.zeros(B, H, device=dev)
        if self.memory == 'shared': hs = torch.zeros(B, H, device=dev); cs = torch.zeros(B, H, device=dev)
        else: hm = torch.zeros(B * self.nsat, H, device=dev); cm = torch.zeros(B * self.nsat, H, device=dev)
        ar = torch.arange(B, device=dev); ks = range(WIN - self.hist, WIN); last = None
        for k in ks:
            e = g0 + k; a = D.OFF[e]; n = D.OFF[e + 1] - a; tot = int(n.sum())
            bo = torch.repeat_interleave(ar, n)
            idx = torch.repeat_interleave(a, n) + torch.arange(tot, device=dev) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
            si = torch.arange(tot, device=dev); xs = D.SATF[idx] * self.sat_mask
            if self.memory == 'shared': hin, cin = hs[bo], cs[bo]
            else: mid = bo * self.nsat + D.SID[idx]; hin, cin = hm[mid], cm[mid]
            ei = {}
            if self.edges in ('star', 'star+mesh'):
                ei[('receiver', 'to', 'satellite')] = torch.stack([bo, si]); ei[('satellite', 'rev_to', 'receiver')] = torch.stack([si, bo])
            elif self.edges == 'sat2rec': ei[('satellite', 'rev_to', 'receiver')] = torch.stack([si, bo])
            elif self.edges == 'none':
                emp = torch.empty((2, 0), dtype=torch.long, device=dev)
                ei[('receiver', 'to', 'satellite')] = emp; ei[('satellite', 'rev_to', 'receiver')] = emp
            if self.edges in ('mesh', 'star+mesh'):            # all ordered satellite pairs within each window, no self-loops
                c = n[bo]; src = torch.repeat_interleave(si, c)
                dst = torch.repeat_interleave((torch.cumsum(n, 0) - n)[bo], c) + torch.arange(int(c.sum()), device=dev) \
                    - torch.repeat_interleave(torch.cumsum(c, 0) - c, c)
                keep = src != dst; ei[('satellite', 'link', 'satellite')] = torch.stack([src[keep], dst[keep]])
            if rec == 'none': xr = torch.zeros(B, self.rec_dim, device=dev)
            elif rec == 'latlon+motion': xr = torch.cat([D.REC[e], D.MOT[e]], 1)
            elif rec == 'motion': xr = torch.cat([torch.zeros(B, 2, device=dev), D.MOT[e]], 1)
            else: xr = D.REC[e]
            if self.pool:                                       # mean satellite features of the epoch + satellite count
                cnt = n.to(xs.dtype)[:, None]
                xr = torch.cat([xr, torch.zeros(B, xs.shape[1], device=dev).index_add(0, bo, xs) / cnt.clamp(min=1), cnt / self.nsat], 1)
            if self.edges == 'mesh':
                xm = torch.cat([xs, xr[bo]], 1) if self.mesh_rec else xs
                ho, co = self.gclstm({'satellite': xm}, ei, {'satellite': hin}, {'satellite': cin})
            else:
                ho, co = self.gclstm({'receiver': xr, 'satellite': xs}, ei, {'receiver': hr, 'satellite': hin}, {'receiver': cr, 'satellite': cin})
                hr, cr = ho['receiver'], co['receiver']
            if self.memory == 'shared':
                cnt = torch.bincount(bo, minlength=B); has = (cnt > 0)[:, None]; cnt = cnt.clamp(min=1)[:, None]
                hs = torch.where(has, torch.zeros(B, H, device=dev).index_add(0, bo, ho['satellite']) / cnt, hs)
                cs = torch.where(has, torch.zeros(B, H, device=dev).index_add(0, bo, co['satellite']) / cnt, cs)
            else:
                hm = hm.index_put((mid,), ho['satellite']); cm = cm.index_put((mid,), co['satellite'])
                if self.memory == 'cold':
                    present = torch.zeros(B * self.nsat, 1, device=dev); present[mid] = 1.0
                    hm = hm * present; cm = cm * present
            last = (ho['satellite'], bo)
        if self.edges == 'mesh':                                # no receiver node: mean of the satellites at the last epoch
            hsat, bo = last; cnt = torch.bincount(bo, minlength=B).clamp(min=1)[:, None]
            return torch.zeros(B, H, device=dev).index_add(0, bo, hsat) / cnt
        return hr

    def forward(self, D, g0, rec='latlon', head='reg'):
        h = self.dropout(self.encode(D, g0, rec))
        if head == 'both': return self.linear_out(h), self.clf(h)
        return self.linear_out(h) if head == 'reg' else self.clf(h)


# ===================================================================================== baselines (paper Section V-D)
# Same inputs as JaGNet (z-scored GPS [SNR, az, el] + the run's receiver input), same windows, splits, targets, loss,
# optimiser and early stopping; each is trained like `pooled` (one corrector over all jammed settings).
def _rec_grid(D, g0, rec, W=WIN):
    """Receiver input of every epoch of each window: [B, W, rec_dim] (same encoding as JaGNet.encode)."""
    B, dev = g0.shape[0], g0.device; e = g0[:, None] + torch.arange(W, device=dev)[None]
    if rec == 'none': return torch.zeros(B, W, 2, device=dev)
    if rec == 'latlon+motion': return torch.cat([D.REC[e], D.MOT[e]], -1)
    if rec == 'motion': return torch.cat([torch.zeros(B, W, 2, device=dev), D.MOT[e]], -1)
    return D.REC[e]


def _dense_sats(D, e):
    """Satellites of epochs e [N] -> X [N, S, SAT_DIM] (z-scored SNR, az, el [, extras]), id [N, S] (canonical, GPS = PRN), mask [N, S]."""
    a = D.OFF[e]; n = D.OFF[e + 1] - a; S = max(1, int(n.max()))
    pos = torch.arange(S, device=e.device); M = pos[None, :] < n[:, None]
    idx = (a[:, None] + pos[None, :]).clamp(max=D.SATF.shape[0] - 1)
    return D.SATF[idx] * M[..., None], torch.where(M, D.SID[idx], torch.zeros_like(idx)), M


class GINLayer(nn.Module):
    """GIN (Xu et al. 2019) on the complete inter-satellite graph without self-loops (Mohanty & Gao 2023 connect satellites
    of the same constellation; GPS only -> complete): h_v' = MLP((1 + eps) h_v + sum_{u != v} h_u), eps learnable (GIN-eps).
    With eps fixed at 0 (torch_geometric GINConv default) every node gets the same input on a complete graph, so the
    model would only see the sum of the raw satellite features."""
    def __init__(self, mlp):
        super().__init__(); self.mlp = mlp; self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, h, M):
        h = h * M[..., None]
        return self.mlp((1 + self.eps) * h + (h.sum(1, keepdim=True) - h)) * M[..., None]


class GCNNBase(nn.Module):
    """GCNN adapted from Mohanty & Gao (2023), as described in the paper: two GIN layers (hidden 32) on the inter-satellite
    graph, no receiver node, global mean pooling, MLP head; purely spatial (the window's last epoch only)."""
    def __init__(self, hidden=32, dropout=0.25, n_classes=0):
        super().__init__()
        self.g1 = GINLayer(nn.Sequential(nn.Linear(SAT_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden)))
        self.g2 = GINLayer(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.LayerNorm(hidden)))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout)); self.reg_out = nn.Linear(hidden, 2)
        if n_classes: self.clf = nn.Linear(hidden, n_classes)

    def features(self, D, g0, rec):
        X, _, M = _dense_sats(D, g0 + WIN - 1)
        h = torch.relu(self.g1(X, M)); h = torch.relu(self.g2(h, M))
        return self.head((h * M[..., None]).sum(1) / M.sum(1, keepdim=True).clamp(min=1))

    forward = lambda self, D, g0, rec='none', head='reg': _heads(self, self.features(D, g0, rec), head)


class MAB(nn.Module):
    """Multihead attention block of Lee et al. (2019) with layer norm, as in their reference code:
    H = LN(fc_q(Q) + Attention(Q, K, V)), MAB = LN(H + ReLU(fc_o(H))); per-head scaling 1/sqrt(d_head)."""
    def __init__(self, dq, dk, dv, heads):
        super().__init__(); self.dv, self.h = dv, heads
        self.fc_q, self.fc_k, self.fc_v, self.fc_o = nn.Linear(dq, dv), nn.Linear(dk, dv), nn.Linear(dk, dv), nn.Linear(dv, dv)
        self.ln0, self.ln1 = nn.LayerNorm(dv), nn.LayerNorm(dv)

    def forward(self, Q, K, kmask=None):                  # kmask [B, Nk]: True = valid key
        q, k, v = self.fc_q(Q), self.fc_k(K), self.fc_v(K)
        B, Nq, Nk, d = q.shape[0], q.shape[1], k.shape[1], self.dv // self.h
        qh, kh, vh = (x.view(B, -1, self.h, d).transpose(1, 2) for x in (q, k, v))
        A = qh @ kh.transpose(-1, -2) / math.sqrt(d)
        if kmask is not None: A = A.masked_fill(~kmask[:, None, None, :], -1e9)
        O = self.ln0(q + (torch.softmax(A, -1) @ vh).transpose(1, 2).reshape(B, Nq, self.dv))
        return self.ln1(O + torch.relu(self.fc_o(O)))


class SetTransformerBase(nn.Module):
    """Set Transformer (Lee et al. 2019) as adapted in the paper: the 10-s window is one unordered set of satellite
    observations (order discarded); separate projections of satellite (3) and receiver features to 64; two SABs; pooling
    by a MAB whose query is the receiver state (last epoch) instead of learnable seeds; two SABs on the pooled token
    (decoder, as in Kanhere et al. 2022); MLP head."""
    def __init__(self, rec_dim, dim=64, heads=4, dropout=0.2, n_classes=0):
        super().__init__()
        self.enc_sat, self.enc_rec = nn.Linear(SAT_DIM, dim), nn.Linear(rec_dim, dim)
        self.enc = nn.ModuleList([MAB(dim, dim, dim, heads) for _ in range(2)])
        self.pool = MAB(dim, dim, dim, heads)
        self.dec = nn.ModuleList([MAB(dim, dim, dim, heads) for _ in range(2)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim), nn.ReLU()); self.reg_out = nn.Linear(dim, 2)
        if n_classes: self.clf = nn.Linear(dim, n_classes)

    def features(self, D, g0, rec):
        B = g0.shape[0]; e = (g0[:, None] + torch.arange(WIN, device=g0.device)[None]).reshape(-1)
        X, _, M = _dense_sats(D, e); X, M = X.reshape(B, -1, X.shape[-1]), M.reshape(B, -1)
        h = self.enc_sat(X)
        for blk in self.enc: h = blk(h, h, M)
        z = self.pool(self.enc_rec(_rec_grid(D, g0, rec)[:, -1:]), h, M)
        for blk in self.dec: z = blk(z, z)
        return self.head(z[:, 0])

    forward = lambda self, D, g0, rec='latlon', head='reg': _heads(self, self.features(D, g0, rec), head)


class TSTBase(nn.Module):
    """Temporal Set Transformer (paper): every 1-s snapshot is encoded by the Set Transformer (two SABs + pooling MAB with
    the receiver state of that epoch as query); the 10 embeddings go through an LSTM whose final hidden state gives the
    correction. An epoch without satellites falls back to the receiver embedding."""
    def __init__(self, rec_dim, dim=64, heads=4, dropout=0.2, n_classes=0):
        super().__init__()
        self.enc_sat, self.enc_rec = nn.Linear(SAT_DIM, dim), nn.Linear(rec_dim, dim)
        self.enc = nn.ModuleList([MAB(dim, dim, dim, heads) for _ in range(2)])
        self.pool = MAB(dim, dim, dim, heads)
        self.lstm = nn.LSTM(dim, dim, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, dim), nn.ReLU()); self.reg_out = nn.Linear(dim, 2)
        if n_classes: self.clf = nn.Linear(dim, n_classes)

    def features(self, D, g0, rec):
        B = g0.shape[0]; e = (g0[:, None] + torch.arange(WIN, device=g0.device)[None]).reshape(-1)
        X, _, M = _dense_sats(D, e)
        h = self.enc_sat(X)
        for blk in self.enc: h = blk(h, h, M)
        r = self.enc_rec(_rec_grid(D, g0, rec).reshape(B * WIN, 1, -1))
        z = torch.where(M.any(1)[:, None], self.pool(r, h, M)[:, 0], r[:, 0])
        _, (hn, _) = self.lstm(z.reshape(B, WIN, -1))
        return self.head(hn[-1])

    forward = lambda self, D, g0, rec='latlon', head='reg': _heads(self, self.features(D, g0, rec), head)


def _slot_grid(D, g0, rec, nslot=None):
    """Fixed-size multivariate series of each window: [B, W, nslot*(SAT_DIM+1) + rec_dim] = per epoch one slot per
    canonical satellite id (GPS-only: 32 PRN slots) x [SNR, az, el (+ extras)] (zero-padded) + presence flags + receiver input."""
    nslot = nslot or NSLOT; F = SAT_DIM + 1
    B = g0.shape[0]; e = (g0[:, None] + torch.arange(WIN, device=g0.device)[None]).reshape(-1)
    X, P, M = _dense_sats(D, e)
    M = M & (P >= 1) & (P <= nslot)                                   # canonical id 1..nslot -> slot 0..nslot-1
    vals = torch.cat([X, torch.ones_like(X[..., :1])], -1) * M[..., None]
    G = torch.zeros(B * WIN, nslot, F, device=g0.device)
    G.scatter_add_(1, (P - 1).clamp(0, nslot - 1)[..., None].expand(-1, -1, F), vals)
    return torch.cat([G.reshape(B, WIN, -1), _rec_grid(D, g0, rec)], -1)


class TSMixerBase(nn.Module):
    """TSMixer (Chen et al. 2023, basic model of the reference code): per epoch a fixed-size vector = 32 GPS PRN slots x
    [SNR, az, el] (zero-padded) + 32 presence flags + receiver features; residual blocks of time mixing (Dense over the 10
    epochs) and feature mixing (Dense ff_dim -> Dense C), pre-norm with layer norm over (time, channel) (reference option
    'L'), ReLU, dropout; temporal projection to one step, then Dense -> 2-D correction."""
    def __init__(self, rec_dim, n_block=2, ff_dim=64, dropout=0.1, nslot=None, n_classes=0):
        super().__init__(); nslot = nslot or NSLOT
        L, C = WIN, nslot * (SAT_DIM + 1) + rec_dim; self.L, self.C, self.nslot = L, C, nslot
        self.blocks = nn.ModuleList([nn.ModuleDict(dict(n1=nn.LayerNorm([L, C]), t=nn.Linear(L, L), n2=nn.LayerNorm([L, C]),
                                                        f1=nn.Linear(C, ff_dim), f2=nn.Linear(ff_dim, C))) for _ in range(n_block)])
        self.drop = nn.Dropout(dropout); self.proj = nn.Linear(L, 1); self.reg_out = nn.Linear(C, 2)
        if n_classes: self.clf = nn.Linear(C, n_classes)

    def features(self, D, g0, rec):
        x = _slot_grid(D, g0, rec, self.nslot)                                     # [B, L, C]
        for b in self.blocks:
            x = x + self.drop(torch.relu(b['t'](b['n1'](x).transpose(1, 2)))).transpose(1, 2)
            x = x + self.drop(b['f2'](self.drop(torch.relu(b['f1'](b['n2'](x))))))
        return self.proj(x.transpose(1, 2))[..., 0]

    forward = lambda self, D, g0, rec='latlon', head='reg': _heads(self, self.features(D, g0, rec), head)


BASELINES = {'gcnn': ('gcnn', 'GCNN (Mohanty & Gao)'), 'tsmixer': ('tsmixer', 'TSMixer'), 'st': ('set_transformer', 'Set Transformer'),
             'tst': ('tst', 'Set Transformer + LSTM')}


def _heads(m, z, head):
    """Output heads of a baseline, as in JaGNet: correction (2) and, for the two-head version, classification."""
    if head == 'both': return m.reg_out(z), m.clf(z)
    return m.reg_out(z) if head == 'reg' else m.clf(z)


def make_baseline(name, rec, n_classes=0):
    rd, k = (5 if rec in ('latlon+motion', 'motion') else 2), n_classes
    return {'gcnn': lambda: GCNNBase(n_classes=k), 'tsmixer': lambda: TSMixerBase(rd, n_classes=k),
            'st': lambda: SetTransformerBase(rd, n_classes=k), 'tst': lambda: TSTBase(rd, n_classes=k)}[name]()


class Z:
    def __init__(self, X):
        X = np.asarray(X, np.float64); self.m = X.mean(0); s = X.std(0); s[s == 0] = 1.0; self.s = s
    def __call__(self, X): return (np.asarray(X, np.float64) - self.m) / self.s
    def inv(self, X): return np.asarray(X, np.float64) * self.s + self.m


def fit_scalers(runs):
    sc = {'rec': Z(np.vstack([r['rec'] for r in runs])), 'sat': Z(np.vstack([r['satf'] for r in runs])),
          'tgt': Z(np.vstack([r['tgt'] for r in runs]))}
    if all('mot' in r for r in runs): sc['spd'] = Z(np.vstack([r['mot'][:, :1] for r in runs]))
    return sc


def wstarts(t):
    """Window starts (stride WIN) whose target epoch has at least `hist` epochs of history inside the run."""
    h = CFG.get('hist', WIN) if CFG else WIN
    return [s for s in range(0, t - WIN + 1, WIN) if s >= max(0, h - WIN)]


def make_model(n_classes=0, rec='latlon'):
    return JaGNet(CFG['hidden'], n_classes, edges=CFG.get('edges', 'star'), memory=CFG.get('memory', 'persat'),
                   hist=CFG.get('hist', WIN), sat_feats=CFG.get('sat_feats', 'snr,az,el'),
                   rec_dim=5 if rec in ('latlon+motion', 'motion') else 2, conv=CFG.get('conv', 'sage'),
                   pool=bool(CFG.get('pool', False)), mesh_rec=bool(CFG.get('mesh_rec', False)))


class TData:
    """All runs of a split as flat tensors; windows = (run index, global start epoch), stride = WIN."""
    def __init__(self, runs, sc, dev):
        T = [len(r['itow']) for r in runs]; self.start = np.cumsum([0] + T[:-1])
        offs, base = [], 0
        for r in runs: offs.append(r['off'][:-1] + base); base += int(r['off'][-1])
        self.REC = torch.tensor(sc['rec'](np.vstack([r['rec'] for r in runs])), dtype=torch.float32, device=dev)
        self.TGT = torch.tensor(sc['tgt'](np.vstack([r['tgt'] for r in runs])), dtype=torch.float32, device=dev)
        self.SATF = torch.tensor(sc['sat'](np.vstack([r['satf'] for r in runs])), dtype=torch.float32, device=dev)
        self.SID = torch.tensor(np.concatenate([r['sid'] for r in runs]), dtype=torch.long, device=dev)
        if 'spd' in sc and all('mot' in r for r in runs):
            mo = np.vstack([r['mot'] for r in runs]); mo = np.c_[sc['spd'](mo[:, :1]), mo[:, 1:]]
        else: mo = np.zeros((sum(T), 3))
        self.MOT = torch.tensor(mo, dtype=torch.float32, device=dev)
        self.OFF = torch.tensor(np.concatenate(offs + [np.array([base])]), dtype=torch.long, device=dev)
        self.windows = [(i, int(self.start[i]) + s) for i, t in enumerate(T) for s in wstarts(t)]
        self.g0 = torch.tensor([g for _, g in self.windows], dtype=torch.long, device=dev)


# ===================================================================================== jobs
CFG, CACHE = {}, None


def _init(cfg, wid_q=None):
    global CFG, CACHE, SAT_DIM, NSLOT
    CFG = dict(cfg); torch.set_num_threads(CFG['threads'])
    if CFG['device'].startswith('cuda') and torch.cuda.device_count() > 1 and wid_q is not None:
        CFG['device'] = f'cuda:{wid_q.get() % torch.cuda.device_count()}'
    CACHE = pickle.load(open(os.path.join(CFG['out'], 'cache.pkl'), 'rb'))
    rs = [r for r in CACHE['runs'] if len(r['sid'])]
    SAT_DIM = int(rs[0]['satf'].shape[1]) if rs else 3                     # 3 = [SNR, az, el] (GPS-only paper runs)
    NSLOT = max(32, max(int(r['sid'].max()) for r in rs)) if rs else 32      # canonical satellite ids (GPS = PRN 1..32)


def sites_sorted(): return sorted(CACHE['sites'])


def val_mode():
    return CFG['val'] if CFG['val'] != 'auto' else ('site' if len(CACHE['sites']) >= 5 else 'run')


def keep_fn(name):
    if name.startswith('cor_'): c = name[4:]; return lambda r: r['cond'] == c
    if name == 'pooled': return lambda r: r['cond'] != 'NONE'
    return lambda r: r['cond'] in CLS_FULL                                  # multi, base2_<name>


def route_split():
    tr, va, te = CFG.get('route_split', '1,2,3/4/5').split('/')
    return tuple({int(x) for x in part.split(',') if x} for part in (tr, va, te))


def split(fold, name):
    keep, runs = keep_fn(name), CACHE['runs']
    if CACHE.get('mode') == 'route':                 # within-route: whole runs to train / validation / test
        trn, van, ten = route_split(); rr = [r for r in runs if r['site'] == fold]
        return ([r for r in rr if r['run'] in trn and keep(r)], [r for r in rr if r['run'] in van and keep(r)],
                sorted([r for r in rr if r['run'] in ten], key=lambda r: (r['cond'], r['run'])))
    return _lolo(fold, keep)


def _lolo(fold, keep):
    """Static leave-one-location-out split of the runs that pass `keep`."""
    runs, S = CACHE['runs'], sites_sorted()
    others = [s for s in S if s != fold]
    if val_mode() == 'site':
        vs = S[(S.index(fold) + 1) % len(S)]
        tr = [r for r in runs if r['site'] in others and r['site'] != vs and keep(r)]
        va = [r for r in runs if r['site'] == vs and keep(r)]
    else:
        tr = [r for r in runs if r['site'] in others and r['run'] != CFG['val_run'] and keep(r)]
        va = [r for r in runs if r['site'] in others and r['run'] == CFG['val_run'] and keep(r)]
    if not va or not tr:      # validation site lacks this setting -> validate on run --val-run of the training sites
        tr = [r for r in runs if r['site'] in others and r['run'] != CFG['val_run'] and keep(r)]
        va = [r for r in runs if r['site'] in others and r['run'] == CFG['val_run'] and keep(r)]
    te = sorted([r for r in runs if r['site'] == fold], key=lambda r: (r['cond'], r['run']))
    return tr, va, te


def train(kind, tr, va, classes, seed, rec):
    """kind: 'cor' (correction head, one jamming setting), 'pooled' (correction head, all jammed settings), 'multi' (JaGNet with
    both heads) or 'base2_<name>' (a baseline with both heads). Early stopping on the validation loss, best weights kept."""
    dev = torch.device(CFG['device'])
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    base2 = kind.startswith('base2_')
    sc = fit_scalers(tr)
    if kind == 'multi' or base2: sc['tgt'] = Z(np.vstack([r['tgt'] for r in tr if r['cond'] != 'NONE']))   # correction target: jammed runs
    Dt = TData(tr, sc, dev); Dv = TData(va, sc, dev) if va else None
    cor = kind in ('cor', 'pooled'); multi = not cor
    if multi:
        jt = torch.tensor([tr[i]['cond'] != 'NONE' for i, _ in Dt.windows], device=dev)
        if Dv is not None: jv = torch.tensor([va[i]['cond'] != 'NONE' for i, _ in Dv.windows], device=dev)
        ci = {c: i for i, c in enumerate(classes)}
        yt = torch.tensor([ci[tr[i]['cond']] for i, _ in Dt.windows], device=dev)
        if Dv is not None: yv = torch.tensor([ci[va[i]['cond']] for i, _ in Dv.windows], device=dev)
    model = (make_baseline(kind.split('_', 1)[1], rec, len(classes)) if base2 else make_model(0 if cor else len(classes), rec)).to(dev)
    lreg, lce = nn.SmoothL1Loss(beta=CFG['beta']), nn.CrossEntropyLoss()
    def mloss(D, g0, ix, y, jm):                                   # two-head loss: correction on jammed windows + identification
        reg, lg = model(D, g0, rec, 'both'); l = lce(lg, y[ix])
        m = jm[ix]
        return l + lreg(reg[m], D.TGT[g0[m] + WIN - 1]) if bool(m.any()) else l
    model.eval()
    with torch.no_grad(): model(Dt, Dt.g0[:1], rec, 'reg')                     # materialise lazy SAGEConv weights
    opt = torch.optim.Adam([prm for prm in model.parameters() if prm.requires_grad], lr=CFG['lr'], weight_decay=CFG['wd_cor'])
    lf = nn.SmoothL1Loss(beta=CFG['beta'])
    bs = CFG['bs_cor'] if kind == 'cor' else CFG['bs_pooled']
    max_ep, pat = (CFG['ep_cor'], CFG['pat_cor']) if kind == 'cor' else (CFG['ep_pooled'], CFG['pat_pooled'])
    best, state, bad, ep = float('inf'), copy.deepcopy(model.state_dict()), 0, 0
    tm = torch.tensor(sc['tgt'].m, device=dev, dtype=torch.float32); ts = torch.tensor(sc['tgt'].s, device=dev, dtype=torch.float32)
    for ep in range(1, max_ep + 1):
        model.train(); perm = torch.randperm(len(Dt.g0), device=dev)
        for k in range(0, len(perm), bs):
            ix = perm[k:k + bs]; g0 = Dt.g0[ix]
            if multi: loss = mloss(Dt, g0, ix, yt, jt)
            else: loss = lf(model(Dt, g0, rec, 'reg'), Dt.TGT[g0 + WIN - 1])
            opt.zero_grad(); loss.backward(); opt.step()
        if Dv is None: continue                                                  # no validation runs: keep the final weights
        model.eval(); v = 0.0
        with torch.no_grad():
            for k in range(0, len(Dv.g0), CFG['bs_eval']):
                g0 = Dv.g0[k:k + CFG['bs_eval']]
                if multi:
                    ix = torch.arange(k, k + len(g0), device=dev); v += float(mloss(Dv, g0, ix, yv, jv)) * len(g0)
                else:
                    p = model(Dv, g0, rec, 'reg') * ts + tm; t = Dv.TGT[g0 + WIN - 1] * ts + tm
                    v += float(torch.linalg.norm(p - t, dim=1).sum())
        v /= max(1, len(Dv.g0))
        if v < best - 1e-7: best, state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= pat: break
    if Dv is None: state, best = copy.deepcopy(model.state_dict()), float('nan')
    model.load_state_dict(state); model.eval()
    return model, sc, best, ep


def infer(kind, model, sc, te, rec, classes):
    dev = torch.device(CFG['device']); Dte = TData(te, sc, dev); out = []
    with torch.no_grad():
        for k in range(0, len(Dte.g0), CFG['bs_eval']):
            g0 = Dte.g0[k:k + CFG['bs_eval']]
            if kind == 'multi':
                reg, lg = model(Dte, g0, rec, 'both')
                out.append(np.c_[sc['tgt'].inv(reg.cpu().numpy()), torch.softmax(lg, 1).cpu().numpy()])
            else: out.append(sc['tgt'].inv(model(Dte, g0, rec, 'reg').cpu().numpy()))
    return np.vstack(out)


def _claim(path):
    """Atomically claim a job (lock file). A lock is stale if its process is gone or it is > 12 h old."""
    lock, host = path + '.lock', socket.gethostname()
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f'{os.getpid()}@{host}@{time.time():.0f}'.encode()); os.close(fd); return lock
        except FileExistsError:
            try: pid, h, t = open(lock).read().split('@'); pid, t = int(pid), float(t)
            except Exception: pid, h, t = -1, '', 0.0
            alive = h != host                       # other host: trust the lock unless it is old
            if h == host and pid > 0:
                try: os.kill(pid, 0); alive = True
                except ProcessLookupError: alive = False
                except PermissionError: alive = True
            if alive and time.time() - t < 12 * 3600: return None
            try: os.remove(lock)
            except FileNotFoundError: pass
    return None


def job(spec):
    seed, fold, name = spec
    path = os.path.join(CFG['out'], 'jobs', f's{seed}__{fold}__{name}.npz')
    if os.path.exists(path): return spec, 'cached', 0.0
    lock = _claim(path)
    if lock is None: return spec, 'claimed by another run', 0.0
    try: return _job(spec, path)
    except Exception as e:                  # one failing job must not stop the run; nothing is saved, so a rerun retries it
        import traceback; traceback.print_exc()
        return spec, f'FAILED ({type(e).__name__}: {str(e)[:160]}) -> rerun the same command to retry', 0.0
    finally:
        try: os.remove(lock)
        except FileNotFoundError: pass


def _job(spec, path):
    seed, fold, name = spec
    if fold.startswith(TPFX): return _tjob(spec, path)
    t0 = time.time()
    tr, va, te = split(fold, name)
    if not tr or not va:
        np.savez(path, empty=True); return spec, 'no training/validation data', 0.0
    kind = name if name in ('pooled', 'multi') or name.startswith('base2_') else 'cor'
    classes = CLS_FULL if kind == 'multi' or kind.startswith('base2_') else []
    rec = CFG['cor_rec']
    model, sc, best, ep = train(kind, tr, va, classes, zlib.crc32(f'{seed}|{fold}|{name}'.encode()), rec)
    pred = infer('multi' if classes else 'cor', model, sc, te, rec, classes)
    tmp = path[:-4] + '.tmp.npz'
    np.savez(tmp, pred=pred, best=best, epochs=ep, classes=np.array(classes), n_train=len(tr), n_val=len(va))
    os.replace(tmp, path)
    return spec, f'epochs {ep} best-val {best:.3f}', time.time() - t0


def cfg_from(a):
    dev = a.device
    if dev == 'auto': dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    return dict(out=a.out, device=dev, hidden=a.hidden, lr=1e-3, wd_cor=1e-2, beta=1e-2,
                bs_cor=a.bs_cor, bs_pooled=a.bs_pooled, bs_eval=512, ep_cor=a.ep_cor, pat_cor=a.pat_cor,
                ep_pooled=a.ep_pooled, pat_pooled=a.pat_pooled, val=a.val, val_run=a.val_run, threads=a.threads,
                cor_rec=a.cor_rec or paper_rec(a.out), hist=a.hist, edges=a.edges, memory=a.memory, sat_feats=a.sat_feats,
                route_split=a.route_split, conv=a.conv)


def paper_rec(out):
    """Receiver input of the paper for the cache in out: none at the static locations, position, speed and heading on the routes."""
    p = os.path.join(out, 'cache.pkl')
    return 'latlon+motion' if os.path.exists(p) and pickle.load(open(p, 'rb')).get('mode') == 'route' else 'none'


RESULT_KEYS = dict(hidden=None, lr=None, wd_cor=None, beta=None, bs_cor=None, bs_pooled=None, ep_cor=None, pat_cor=None,
                   ep_pooled=None, pat_pooled=None, val=None, val_run=None, cor_rec=None, hist=WIN, edges='star', memory='persat',
                   sat_feats='snr,az,el', route_split='1,2,3/4/5', conv='sage', pool=False, mesh_rec=False)


def check_config(folder, cfg, force):
    """Refuse to add jobs to a folder whose finished jobs were trained with different settings."""
    p = os.path.join(folder, 'config.json')
    if not os.path.exists(p): return
    old = json.load(open(p))
    diff = {k: (old.get(k, d), cfg.get(k, d)) for k, d in RESULT_KEYS.items() if old.get(k, d) != cfg.get(k, d)}
    if diff and not force:
        sys.exit(f'{folder} already holds results trained with different settings {diff} (old, new). '
                 f'Use a new --out folder, the same flags, or --force if you really mean it.')
    done = glob.glob(os.path.join(folder, 'jobs', '*.npz'))
    if done and old.get('cache_md5') and cfg.get('cache_md5') and old['cache_md5'] != cfg['cache_md5'] and not force:
        sys.exit(f'{folder} already holds {len(done)} results computed from a different cache.pkl (prep was re-run since). '
                 f'Use a new --out folder, delete its jobs/ folder, or --force if you really mean it.')


def write_json(path, obj):
    """Atomic write: parallel processes sharing a results folder never see a half-written file."""
    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w') as f: json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def cache_md5(folder):
    import hashlib
    return hashlib.md5(open(os.path.join(folder, 'cache.pkl'), 'rb').read()).hexdigest()


def run(a):
    import multiprocessing as mp
    cfg = cfg_from(a); os.makedirs(os.path.join(a.out, 'jobs'), exist_ok=True); cfg['cache_md5'] = cache_md5(a.out)
    check_config(a.out, cfg, a.force)
    write_json(os.path.join(a.out, 'config.json'), cfg)
    cache = pickle.load(open(os.path.join(a.out, 'cache.pkl'), 'rb'))
    folds = a.folds.split(',') if a.folds else sorted(cache['sites'])
    names = [n for n in MODELS if not a.models or any(n.startswith(m) for m in a.models.split(','))]
    longn = [n for n in names if not n.startswith('cor_')]; shortn = [n for n in names if n.startswith('cor_')]
    seeds = range(a.seed_from, a.seeds)
    specs = [(s, f, n) for n in longn for s in seeds for f in folds] + [(s, f, n) for s in seeds for n in shortn for f in folds]
    ctx = mp.get_context('spawn'); q = ctx.Queue()
    for i in range(a.workers): q.put(i)
    log = open(os.path.join(a.out, 'run.log'), 'a'); t0 = time.time(); done = failed = skipped = 0
    vm = cfg['val'] if cfg['val'] != 'auto' else ('site' if len(cache['sites']) >= 5 else 'run')
    print(f'{len(specs)} jobs on {a.workers} workers, device {cfg["device"]}, folds {folds}, validation by {vm}', flush=True)
    with ctx.Pool(a.workers, initializer=_init, initargs=(cfg, q)) as p:
        for spec, msg, dt in p.imap_unordered(job, specs):
            done += 1; el = time.time() - t0
            line = f'[{done}/{len(specs)} {el / 60:6.1f} min, eta {el / done * (len(specs) - done) / 60:6.1f} min] seed {spec[0]} {spec[1]:10s} {spec[2]:13s} {msg} ({dt:.0f}s)'
            print(line, flush=True); log.write(line + '\n'); log.flush()
            failed += msg.startswith('FAILED'); skipped += msg == 'claimed by another run'
    print(f'done: {len(specs) - failed - skipped} jobs finished or cached, {failed} failed, {skipped} left to other runs'
          + (' -> rerun the same command to retry the failed ones' if failed else ''), flush=True)


def selftest(a):
    """Checks that the batched forward computes the same outputs as a forward over one window at a time, and times one
    training epoch of the two-head model."""
    cfg = cfg_from(a); _init(cfg)
    dev = torch.device(CFG['device']); runs = CACHE['runs']
    sub = [r for r in runs if r['cond'] in ('NONE', 'CW-45', 'FM-60')][:12]
    sc = fit_scalers(sub); D = TData(sub, sc, dev)
    torch.manual_seed(0); m = make_model(len(CLS_FULL), CFG['cor_rec']).to(dev).eval()
    with torch.no_grad():
        g0 = D.g0[:16]; br, bc = m(D, g0, CFG['cor_rec'], 'both')
        sr, scl = (torch.cat(x) for x in zip(*[m(D, g0[i:i + 1], CFG['cor_rec'], 'both') for i in range(len(g0))]))
    d1, d2 = float((br - sr).abs().max()), float((bc - scl).abs().max())
    print(f'batched vs per-window forward: max |diff| correction {d1:.2e}, identification {d2:.2e}  ->  {"OK" if max(d1, d2) < 1e-4 else "MISMATCH"}')
    fold = sites_sorted()[0]; tr, va, _ = split(fold, 'multi')
    t0 = time.time(); CFG['ep_pooled'], CFG['pat_pooled'] = 1, 99
    train('multi', tr, va, CLS_FULL, 1, CFG['cor_rec'])
    print(f'timing on {CFG["device"]}: one epoch of the two-head model {time.time() - t0:.1f}s ({len(tr)} training runs, batch {CFG["bs_pooled"]})')


# ===================================================================================== report
def report(a):
    """Tables II and IV to VI: identification, MAE per jamming setting and per held-out location or route, and the summary
    with the references, for JaGNet (multi), JaGNet without the identification head (pooled), the correction head trained on
    the true setting (oracle), the mean offsets and the two-head baselines, with paired comparisons per test recording."""
    cache = pickle.load(open(os.path.join(a.out, 'cache.pkl'), 'rb'))
    cfg = json.load(open(os.path.join(a.out, 'config.json'))); cfg['out'] = a.out; _init(cfg)   # folder may have been moved
    S = sites_sorted(); jd = os.path.join(a.out, 'jobs')
    seeds = sorted({int(f.split('__')[0][1:]) for f in os.listdir(jd) if f.endswith('.npz') and not f.endswith('.tmp.npz')})
    route = cache.get('mode') == 'route'; unit = 'route' if route else 'location'
    B2C = [v[0] + '_2h' for v in BASELINES.values()]
    N2K = {BASELINES[k][0] + '_2h': k for k in BASELINES}                     # two-head baseline column -> model key
    cols = ['raw', 'multi', 'pooled', 'true_setting', 'offset_all', 'offset_true'] + B2C
    V = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))          # col -> setting -> seed -> fold -> MAE cm
    W = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))          # col -> fold -> seed -> window errors (jammed)
    LK = {}
    CS = defaultdict(lambda: defaultdict(Counter))                           # model -> seed -> identification counts
    CT = defaultdict(lambda: defaultdict(Counter))                           # model -> jammer type -> detection counts
    CPW = defaultdict(lambda: defaultdict(Counter))                          # model -> power | (type, power) -> identification counts
    PI = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))      # (fold, recording) -> model -> seed -> identification counts
    PR = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))         # (fold, recording) -> model -> seed -> window errors
    RC = {}                                                                  # (fold, recording) -> jamming setting
    for seed in seeds:
        for fold in S:
            def ld(n):
                p = os.path.join(jd, f's{seed}__{fold}__{n}.npz')
                if not os.path.exists(p): return None
                z = np.load(p, allow_pickle=True)
                return None if 'pred' not in z.files else z
            po = ld('pooled'); mu = ld('multi')
            b2 = {k: ld('base2_' + k) for k in BASELINES}
            P2 = {k: np.array(CLS_FULL)[z['pred'][:, 2:].argmax(1)] for k, z in b2.items() if z is not None}
            cor = {c: ld('cor_' + c) for c in CONDS}
            if po is None and mu is None and all(v is None for v in cor.values()) and not P2: continue
            pm = np.array(CLS_FULL)[mu['pred'][:, 2:].argmax(1)] if mu is not None else None
            tr_c = {c: split(fold, 'cor_' + c)[0] for c in CONDS}
            off = {c: (np.vstack([r['tgt'] for r in tr_c[c]]).mean(0) if tr_c[c] else np.zeros(2)) for c in CONDS}
            te = split(fold, 'multi')[2]
            meta = [(r, s) for r in te for s in wstarts(len(r['itow']))]
            if fold not in LK:                      # one offset over all jammed training runs, jamming setting ignored
                trp = split(fold, 'pooled')[0]; LK[fold] = np.vstack([r['tgt'] for r in trp]).mean(0) if trp else np.zeros(2)
            oa = LK[fold]
            clfs = ([('multi', pm)] if pm is not None else []) + [(BASELINES[k][0] + '_2h', P2[k]) for k in P2]
            c2h = lambda k, i: b2[k]['pred'][i, :2] if P2[k][i] != 'NONE' else np.zeros(2)     # two-head baseline: gated correction
            per = defaultdict(lambda: defaultdict(list))
            for i, (r, s) in enumerate(meta):
                c, y = r['cond'], r['tgt'][s + WIN - 1].astype(np.float64)
                E = lambda v: 100.0 * math.hypot(*(y - v))
                cp = lambda k: np.zeros(2) if k == 'NONE' else (cor[k]['pred'][i] if cor.get(k) is not None else np.full(2, np.nan))
                if c == 'NONE':
                    for nm, P in clfs:
                        p = P[i]; CS[nm][seed]['clean'] += 1; CS[nm][seed]['fa'] += p != 'NONE'
                    continue
                for nm, P in clfs:
                    p = P[i]
                    st = CS[nm][seed]; st['n'] += 1; st['det'] += p != 'NONE'; st['exact'] += p == c
                    ty = p != 'NONE' and p.rstrip('-0123456789') == c.rstrip('-0123456789'); st['type'] += ty
                    st['w5'] += ty and abs(int(p[-3:]) - int(c[-3:])) <= 5
                    ct = CT[nm][c.rstrip('-0123456789')]; ct['n'] += 1; ct['det'] += p != 'NONE'
                    for key in (c[-3:], (c.rstrip('-0123456789'), c[-3:])):
                        cw = CPW[nm][key]; cw['n'] += 1; cw['det'] += p != 'NONE'; cw['type'] += ty; cw['exact'] += p == c
                        cw['w5'] += ty and abs(int(p[-3:]) - int(c[-3:])) <= 5
                    ci = PI[(fold, r['info']['file'])][nm][seed]; ci['n'] += 1; ci['det'] += p != 'NONE'; ci['type'] += ty
                    ci['exact'] += p == c; ci['w5'] += ty and abs(int(p[-3:]) - int(c[-3:])) <= 5
                m = per[c]
                m['raw'].append(E(0)); m['true_setting'].append(E(cp(c)))
                m['pooled'].append(E(po['pred'][i]) if po is not None else np.nan)
                if mu is not None: m['multi'].append(E(mu['pred'][i, :2] if pm[i] != 'NONE' else np.zeros(2)))
                m['offset_true'].append(E(off[c])); m['offset_all'].append(E(oa))
                for k in P2: m[BASELINES[k][0] + '_2h'].append(E(c2h(k, i)))
                rk = (fold, r['info']['file'])                           # per test recording, for the paired comparison
                RC[rk] = c
                if mu is not None: PR[rk]['multi'][seed].append(m['multi'][-1])
                if po is not None: PR[rk]['pooled'][seed].append(m['pooled'][-1])
                for k in P2: PR[rk][BASELINES[k][0] + '_2h'][seed].append(m[BASELINES[k][0] + '_2h'][-1])
                for k in ('true_setting', 'offset_true', 'offset_all'):
                    if m[k] and np.isfinite(m[k][-1]): PR[rk][k][seed].append(m[k][-1])
            for c, mm in per.items():
                for k, v in mm.items():
                    val = float(np.nanmean(v)) if v and np.isfinite(v).any() else np.nan
                    if np.isfinite(val): V[k][c][seed][fold] = val
                    W[k][fold][seed].extend(v)
    if not V: sys.exit('no finished results yet')
    cols = [k for k in cols if k in ('raw', 'multi') or any(V[k][c] for c in V[k])]    # models that were not run are left out
    def agg(k, c):
        d = V[k][c]
        if not d: return np.nan, np.nan, np.nan
        seedmeans = [np.mean(list(f.values())) for f in d.values()]
        folds = defaultdict(list)
        for f in d.values():
            for fo, v in f.items(): folds[fo].append(v)
        return float(np.mean(seedmeans)), float(np.std([np.mean(v) for v in folds.values()])), float(np.std(seedmeans))
    lines = ['# JaGNet results', '',
             (f'Routes: {", ".join(S)} | train/validation/test runs {CFG.get("route_split", "1,2,3/4/5")} | ' if route else
              f'Locations: {", ".join(S)} | validation by {val_mode()} | ') +
             f'seeds: {len(seeds)} | hidden {CFG["hidden"]} | receiver input {CFG.get("cor_rec")} | constellations {"".join(cache["gnss"])}', '',
             'Columns: raw = uncorrected; multi = JaGNet; pooled = JaGNet without the identification head; true_setting = the correction '
             'head trained on the true jamming setting (oracle); offset_all = mean deviation of all jammed training recordings; '
             'offset_true = mean deviation of the training recordings of the true setting (oracle); *_2h = the baselines with two heads.', '',
             '## MAE per jamming setting (Table IV)', '',
             f'Euclidean MAE (cm) over the jammed test windows, mean over the held-out {unit}s and seeds ± SD over the {unit}s. '
             'R = error reduction of JaGNet.', '',
             '| setting | ' + ' | '.join(cols) + ' | R (%) |', '|' + '---|' * (len(cols) + 2)]
    csv = ['setting,' + ','.join(f'{k},{k}_sd_folds,{k}_sd_seeds' for k in cols)]
    tot = defaultdict(list)
    for c in CONDS:
        vals = [agg(k, c) for k in cols]
        if all(np.isnan(v[0]) for v in vals): continue
        for k, v in zip(cols, vals):
            if not np.isnan(v[0]): tot[k].append(v[0])
        vm = dict(zip(cols, vals)); rr = 100 * (1 - vm['multi'][0] / vm['raw'][0]) if np.isfinite(vm['multi'][0]) else np.nan
        lines.append(f'| {c} | ' + ' | '.join('' if np.isnan(m) else f'{m:.1f} ± {sf:.1f}' for m, sf, ss in vals) +
                     f" | {'' if np.isnan(rr) else f'{rr:.1f}'} |")
        csv.append(c + ',' + ','.join(f'{m:.2f},{sf:.2f},{ss:.2f}' for m, sf, ss in vals))
    lines.append('| **mean** | ' + ' | '.join(f'{np.mean(tot[k]):.1f}' if tot[k] else '' for k in cols) + ' |  |')
    def fval(k, fo):
        vs = [np.nanmean(v) for v in W[k][fo].values() if len(v) and np.isfinite(v).any()]
        return float(np.mean(vs)) if vs else np.nan
    lines += ['', f'## MAE per held-out {unit} ({"Table V" if route else "per location"}) and summary (Table VI)', '',
              f'Euclidean MAE (cm) over all jammed test windows of the {unit}, mean over seeds. Error reduction R = 1 - MAE / uncorrected '
              f'MAE, from the means over the {unit}s.', '',
              f'| {unit} | ' + ' | '.join(cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    FV = {fo: {k: fval(k, fo) for k in cols} for fo in S}
    for fo in S:
        if all(np.isnan(v) for v in FV[fo].values()): continue
        lines.append(f'| {fo} | ' + ' | '.join('' if np.isnan(FV[fo][k]) else f'{FV[fo][k]:.1f}' for k in cols) + ' |')
    mrow = {k: np.nanmean([FV[fo][k] for fo in S]) if any(np.isfinite(FV[fo][k]) for fo in S) else np.nan for k in cols}
    lines.append('| **mean MAE** | ' + ' | '.join('' if np.isnan(mrow[k]) else f'{mrow[k]:.1f}' for k in cols) + ' |')
    lines.append('| **error reduction (%)** | ' + ' | '.join('' if np.isnan(mrow[k]) or k == 'raw' else f'{100 * (1 - mrow[k] / mrow["raw"]):.1f}'
                                                         for k in cols) + ' |')
    comp = [k for k in ['pooled'] + B2C + ['true_setting', 'offset_true', 'offset_all'] if any(k in v and 'multi' in v for v in PR.values())]
    if comp:
        def recval(d):
            vs = [np.mean(x) for x in d.values() if x]
            return float(np.mean(vs)) if vs else np.nan
        lines += ['', '## Paired comparison per test recording: JaGNet vs each alternative (Table VI)', '',
                  'Per jammed test recording: MAE averaged over seeds. Δ = alternative minus JaGNet (positive = JaGNet lower). '
                  '95% CI: bootstrap over the recordings (10 000 resamples). p: Wilcoxon signed-rank test.', '',
                  f'| alternative | recordings | Δ (cm) | 95% CI | JaGNet lower on | p | JaGNet lower on {unit}s |', '|---|---|---|---|---|---|---|']
        rng = np.random.default_rng(0)
        for k in comp:
            pairs = np.array([(recval(v['multi']), recval(v[k])) for v in PR.values() if 'multi' in v and k in v], dtype=float).reshape(-1, 2)
            pairs = pairs[np.isfinite(pairs).all(1)]
            if len(pairs) < 3: continue
            d = pairs[:, 1] - pairs[:, 0]
            lo, hi = np.percentile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])
            from scipy.stats import wilcoxon; pv = float(wilcoxon(d).pvalue)
            fs = [fo for fo in S if np.isfinite(FV[fo].get(k, np.nan)) and np.isfinite(FV[fo].get('multi', np.nan))]
            lines.append(f'| {k} | {len(d)} | {d.mean():.1f} | [{lo:.1f}, {hi:.1f}] | {int((d > 0).sum())}/{len(d)} | {pv:.1e} | '
                         f'{sum(FV[fo]["multi"] < FV[fo][k] for fo in fs)}/{len(fs)} |')
    lines += _paired_cells(PR, RC, ['multi'] + [k for k in B2C if any(k in v for v in PR.values())], route, a.out)
    CLN = dict(multi='JaGNet', **{n2: f'{BASELINES[k][1]}, two heads' for n2, k in N2K.items()})
    pc = lambda st, k: f"{100 * st[k] / st['n']:.1f}%" if st['n'] else ''
    lines += ['', '## Identification (Table II)', '',
              'All powers: % of the jammed test windows pooled over the recordings and seeds; false positives: % of the unjammed '
              'windows; FM: % of the FM-jammed windows detected; 5 dB: jammer type correct and power within 5 dB; exact: type and power '
              'correct.', '', '| model | detected | false positives | FM | jammer type | 5 dB | exact |', '|---|---|---|---|---|---|---|']
    for nm in ['multi'] + B2C:
        st = Counter()
        for v in CS[nm].values(): st.update(v)
        if not st['n']: continue
        lines.append(f"| {CLN[nm]} | {pc(st, 'det')} | {100 * st['fa'] / max(1, st['clean']):.1f}% | {pc(CT[nm]['FM'], 'det')} | "
                     f"{pc(st, 'type')} | {pc(st, 'w5')} | {pc(st, 'exact')} |")
    pws = sorted({k for k in CPW['multi'] if isinstance(k, str)}, key=lambda s: -int(s))
    if pws:
        lines += ['', 'JaGNet by jammer power (all jammer types):', '', '| power | windows | detected | FM | jammer type | 5 dB | exact |',
                  '|---|---|---|---|---|---|---|']
        for pw in pws:
            st = CPW['multi'][pw]
            if st['n']: lines.append(f"| {pw} dBm | {st['n']} | {pc(st, 'det')} | {pc(CPW['multi'][('FM', pw)], 'det')} | "
                                     f"{pc(st, 'type')} | {pc(st, 'w5')} | {pc(st, 'exact')} |")
        lines += _paired_ident(PI, ['multi'] + [k for k in B2C if any(k in v for v in PI.values())], CLN)
    open(os.path.join(a.out, 'report.md'), 'w').write('\n'.join(lines) + '\n')
    open(os.path.join(a.out, 'report.csv'), 'w').write('\n'.join(csv) + '\n')
    print('\n'.join(lines))


# ===================================================================================== ablation (two-head model)
ABLATIONS = [
    ('JaGNet (proposed)', {}),
    ('w/o elevation', {'sat_feats': 'snr,az'}), ('w/o azimuth', {'sat_feats': 'snr,el'}), ('w/o SNR', {'sat_feats': 'az,el'}),
    ('w/o SNR/az/el', {'sat_feats': ''}), ('w/ rec coordinates', {'cor_rec': 'latlon'}),
    ('w/o edges (W=10)', {'edges': 'none'}), ('w/o history (W=1)', {'hist': 1}),
    ('satellite mesh only (W=1)', {'edges': 'mesh', 'hist': 1}), ('satellite mesh only (W=10)', {'edges': 'mesh'}),
    ('sat->rec edges only', {'edges': 'sat2rec'}), ('w/ inter-sat edges', {'edges': 'star+mesh'}),
    ('attention aggregation (GATv2)', {'conv': 'gat'}),
    ('memory: cold reset', {'memory': 'cold'}), ('memory: shared state', {'memory': 'shared'}),
    ('window 5', {'hist': 5}), ('window 20', {'hist': 20}), ('window 30', {'hist': 30}),
    ('hidden 16', {'hidden': 16}), ('hidden 32', {'hidden': 32}), ('hidden 128', {'hidden': 128}), ('hidden 256', {'hidden': 256}),
    ('w/o message passing, pooled satellite features (W=10)', {'edges': 'none', 'pool': True}),
]
ROUTE_EXTRA_VARIANTS = [('satellite mesh with receiver inputs (W=10)', {'edges': 'mesh', 'mesh_rec': True})]   # routes only
ROUTE_INPUT_VARIANTS = [('position only (no speed/heading)', {'cor_rec': 'latlon'}),
                        ('speed/heading only (no position)', {'cor_rec': 'motion'}), ('w/o receiver inputs', {'cor_rec': 'none'})]


def get_ablations(mode):
    if mode != 'route': return ABLATIONS
    out = []
    for l, o in ABLATIONS:
        if l == 'w/ rec coordinates': out += ROUTE_INPUT_VARIANTS
        else: out.append((l, o))
    return out + ROUTE_EXTRA_VARIANTS


ABASE = {}


def slug(label): return re.sub(r'[^A-Za-z0-9]+', '_', label).strip('_').lower()


def _ainit(base, wid_q=None):
    global ABASE
    _init(base, wid_q); ABASE = dict(CFG)


def ajob(spec):
    label, seed, fold = spec
    CFG.clear(); CFG.update(ABASE); CFG.update(dict(get_ablations(ABASE.get('ablation_mode', 'static')))[label])
    CFG['out'] = os.path.join(ABASE['out'], 'ablation', slug(label))
    sp, msg, dt = job((seed, fold, 'multi'))
    return (label,) + sp, msg, dt


def ablation(a):
    """Every variant = the two-head model (multi) with one change; proposed = no coordinates, star graph,
    per-satellite memory, 10-epoch history, hidden --hidden. One folder per variant under <out>/ablation/."""
    import multiprocessing as mp
    base = cfg_from(a); base['cache_md5'] = cache_md5(a.out)
    cache = pickle.load(open(os.path.join(a.out, 'cache.pkl'), 'rb'))
    mode = cache.get('mode', 'static'); base['ablation_mode'] = mode
    if mode != 'route': base['cor_rec'] = 'none'                 # static proposed model: no coordinates
    ABL = get_ablations(mode)
    folds = a.folds.split(',') if a.folds else sorted(cache['sites'])
    labels = [l for l, _ in ABL if not a.variants or slug(l) in a.variants.split(',') or l in a.variants.split(',')]
    os.makedirs(os.path.join(a.out, 'ablation'), exist_ok=True)
    bp = os.path.join(a.out, 'ablation', 'base_config.json')
    if os.path.exists(bp) and not a.force:            # a variant added later must use the settings of the existing ones
        old = json.load(open(bp))
        diff = {k: (old.get(k, d), base.get(k, d)) for k, d in RESULT_KEYS.items() if old.get(k, d) != base.get(k, d)}
        if old.get('cache_md5') and old['cache_md5'] != base['cache_md5']: diff['cache.pkl'] = ('other', 'this')
        if diff: sys.exit(f'{bp}: the existing variants were trained with other settings {diff} (old, new). '
                          'Use the flags of the original ablation run (or --force if you really mean it).')
    write_json(bp, base)
    for l in labels:
        d = os.path.join(a.out, 'ablation', slug(l)); os.makedirs(os.path.join(d, 'jobs'), exist_ok=True)
        c = dict(base); c.update(dict(ABL)[l]); c['out'] = d
        check_config(d, c, a.force); write_json(os.path.join(d, 'config.json'), c)
        lk = os.path.join(d, 'cache.pkl')
        if not os.path.exists(lk):
            try: os.symlink(os.path.abspath(os.path.join(a.out, 'cache.pkl')), lk)
            except OSError: pass
    slow = {'hidden 256': 0, 'window 30': 1, 'w/ inter-sat edges': 2, 'window 20': 3, 'hidden 128': 4}
    specs = sorted([(l, s, f) for l in labels for s in range(a.seed_from, a.seeds) for f in folds], key=lambda x: (slow.get(x[0], 9), x[1]))
    ctx = mp.get_context('spawn'); q = ctx.Queue()
    for i in range(a.workers): q.put(i)
    log = open(os.path.join(a.out, 'ablation', 'run.log'), 'a'); t0 = time.time(); done = 0
    print(f'{len(specs)} ablation jobs ({len(labels)} variants x {a.seeds - a.seed_from} seeds x {len(folds)} folds) on {a.workers} workers', flush=True)
    with ctx.Pool(a.workers, initializer=_ainit, initargs=(base, q)) as p:
        for spec, msg, dt in p.imap_unordered(ajob, specs):
            done += 1; el = time.time() - t0
            line = f'[{done}/{len(specs)} {el / 60:6.1f} min, eta {el / done * (len(specs) - done) / 60:6.1f} min] {spec[0]:28s} seed {spec[1]} {spec[2]:10s} {msg} ({dt:.0f}s)'
            print(line, flush=True); log.write(line + '\n'); log.flush()


def ablation_report(a):
    base = json.load(open(os.path.join(a.out, 'ablation', 'base_config.json'))); base['out'] = a.out
    _init(base); mode = CACHE.get('mode', 'static')
    ty = lambda c: c.rstrip('-0123456789')
    out = [f'# Ablation of the two-head JaGNet ({"within-route, held-out test run" if mode == "route" else "leave-one-location-out"}, all 18 settings, '
           f'receiver input of the proposed model: {base.get("cor_rec")})', '',
           'Correction applied when the classification head says jammed. Common windows for every variant: target epoch >= 30 s '
           'into the jammer-on window (needed by the 30-epoch history). Mean +- SD over seeds.', '',
           '| variant | error reduction (%) | MAE (cm) | detected | false alarm | jammer type | exact setting | type & within 5 dB | seeds x folds | '
           'MAE - proposed per test recording: mean [95% CI], Wilcoxon p |',
           '|---|---|---|---|---|---|---|---|---|---|']
    csv = ['variant,reduction,reduction_sd,mae,mae_sd,detected,false_alarm,type,exact,within5,n_jobs']
    FO = defaultdict(lambda: defaultdict(lambda: {'clean': 0, 'fa': 0, 'craw': [], 'cerr': [], 'raw': [], 'err': []}))  # variant -> fold
    keep_f = set(a.folds.split(',')) if getattr(a, 'folds', None) else set(); sfx = '_' + '_'.join(sorted(keep_f)) if keep_f else ''
    rows, REC, IDA, RTYPE = [], {}, {}, {}                 # REC / IDA: variant -> (fold, recording) -> seed -> window errors /
                                                            # (exact setting correct, jammer type correct); RTYPE: recording -> jammer
    for label, ov in get_ablations(mode):
        d = os.path.join(a.out, 'ablation', slug(label), 'jobs')
        if not os.path.isdir(d): continue
        CFG.clear(); CFG.update(base); CFG.update(ov)
        per = defaultdict(lambda: {'err': defaultdict(list), 'raw': defaultdict(list), 'st': Counter()}); n_jobs = 0
        rec_ = REC[label] = defaultdict(lambda: defaultdict(list)); ida_ = IDA[label] = defaultdict(lambda: defaultdict(list))
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('__multi.npz'): continue
            z = np.load(os.path.join(d, fn), allow_pickle=True)
            if 'pred' not in z.files: continue
            seed, fold = int(fn.split('__')[0][1:]), fn.split('__')[1]
            if keep_f and fold not in keep_f: continue                     # --folds: report on these held-out units only
            n_jobs += 1
            te = split(fold, 'multi')[2]; meta = [(r, s0) for r in te for s0 in wstarts(len(r['itow']))]
            pr = z['pred']; cls = np.array(CLS_FULL)[pr[:, 2:].argmax(1)]; P = per[seed]
            for i, (r, s0) in enumerate(meta):
                if s0 < 20 or r['site'] != fold: continue
                c, y, p = r['cond'], r['tgt'][s0 + WIN - 1].astype(np.float64), cls[i]
                F = FO[label][fold]; corr = pr[i, :2] if p != 'NONE' else np.zeros(2)
                if c == 'NONE':
                    P['st']['clean'] += 1; P['st']['fa'] += p != 'NONE'; F['clean'] += 1; F['fa'] += p != 'NONE'
                    F['craw'].append(100 * math.hypot(*y)); F['cerr'].append(100 * math.hypot(*(y - corr))); continue
                P['raw'][c].append(100 * math.hypot(*y)); P['err'][c].append(100 * math.hypot(*(y - corr)))
                F['raw'].append(P['raw'][c][-1]); F['err'].append(P['err'][c][-1])
                rec_[(fold, r['info']['file'])][seed].append(P['err'][c][-1])
                st = P['st']; st['n'] += 1; st['det'] += p != 'NONE'; st['exact'] += p == c
                t_ok = p != 'NONE' and ty(p) == ty(c); st['type'] += t_ok; st['w5'] += t_ok and abs(int(p[-3:]) - int(c[-3:])) <= 5
                ida_[(fold, r['info']['file'])][seed].append((p == c, t_ok)); RTYPE[(fold, r['info']['file'])] = ty(c)
        if not per: continue
        red, mae, cl = [], [], defaultdict(list)
        for P in per.values():
            cs = [c for c in CONDS if P['err'][c]]
            m = np.mean([np.mean(P['err'][c]) for c in cs]); rw = np.mean([np.mean(P['raw'][c]) for c in cs])
            red.append(100 * (1 - m / rw)); mae.append(m); st = P['st']
            for k in ('det', 'type', 'exact', 'w5'): cl[k].append(100 * st[k] / max(1, st['n']))
            cl['fa'].append(100 * st['fa'] / max(1, st['clean']))
        f = lambda v: f'{np.mean(v):.1f}'
        rows.append((label, f'| {label} | {np.mean(red):.1f} +- {np.std(red):.1f} | {np.mean(mae):.1f} +- {np.std(mae):.1f} | {f(cl["det"])}% | '
                            f'{f(cl["fa"])}% | {f(cl["type"])}% | {f(cl["exact"])}% | {f(cl["w5"])}% | {n_jobs} |'))
        csv.append(','.join([label] + [f'{x:.2f}' for x in (np.mean(red), np.std(red), np.mean(mae), np.std(mae), np.mean(cl['det']),
                                                              np.mean(cl['fa']), np.mean(cl['type']), np.mean(cl['exact']), np.mean(cl['w5']))] + [str(n_jobs)]))
    recm = lambda d: {k: float(np.mean([np.mean(v) for v in sd.values() if v])) for k, sd in d.items() if any(sd.values())}
    prop = recm(REC.get('JaGNet (proposed)', {}))
    for label, txt in rows:
        if label == 'JaGNet (proposed)' or not prop: out.append(txt + ' – |'); continue
        vm = recm(REC[label]); out.append(txt + f' {_paired_c({k: vm[k] - prop[k] for k in vm if k in prop}, "fold")} |')
    out += ['', 'Last column: per test recording (mean over its common windows and the seeds), variant minus proposed; positive = the variant '
            'has the larger error. "positive on" counts the recordings where the variant is worse.']
    # identification per test recording: accuracy (%) per seed over its jammed common windows, mean over the seeds
    idm = lambda d, j: {k: float(np.mean([100 * np.mean([x[j] for x in v]) for v in sd.values() if v])) for k, sd in d.items() if any(sd.values())}
    dif = lambda v, r: _paired_c({k: v[k] - r[k] for k in v if k in r}, 'fold', 'pp')
    if IDA.get('JaGNet (proposed)'):
        pe, pt = idm(IDA['JaGNet (proposed)'], 0), idm(IDA['JaGNet (proposed)'], 1)
        out += ['', 'Identification per test recording: variant minus proposed, percentage points of the jammed common windows; positive = '
                'the variant identifies more windows correctly.', '', '| variant | exact setting | jammer type |', '|---|---|---|']
        out += [f'| {l} | {dif(idm(IDA[l], 0), pe)} | {dif(idm(IDA[l], 1), pt)} |' for l, _ in rows if l != 'JaGNet (proposed)']
    # per jammer type: a reset discards most of the history of a satellite under 3CW, little under CW (memory_history.py)
    def cell(dd):
        v = np.array([x for x in dd.values() if np.isfinite(x)])
        if len(v) < 3: return '–'
        c = _cluster(dd)
        lo, hi = (c[0], c[1]) if c else np.percentile(v[np.random.default_rng(0).integers(0, len(v), (10000, len(v)))].mean(1), [2.5, 97.5])
        return f'{v.mean():+.1f} [{lo:.1f}, {hi:.1f}]'
    pairs = [(l, r) for l, r in (('memory: cold reset', 'JaGNet (proposed)'), ('memory: shared state', 'JaGNet (proposed)'))
             if IDA.get(l) and IDA.get(r)]
    if pairs:
        out += ['', 'Memory per jammer type: variant minus reference per test recording, mean [95% CI over the held-out units]; exact '
                'setting in percentage points (positive = the variant identifies more windows correctly), MAE in cm (positive = the '
                'variant has the larger error).', '',
                '| variant | reference | ' + ' | '.join(f'{j}: exact setting (pp) | {j}: MAE (cm)' for j in JAMS) + ' |',
                '|---|---|' + '---|---|' * len(JAMS)]
        for l, rf in pairs:
            ve, rv, vm, rm = idm(IDA[l], 0), idm(IDA[rf], 0), recm(REC[l]), recm(REC[rf]); cells = []
            for j in JAMS:
                ks = [k for k in ve if RTYPE.get(k) == j and k in rv]
                cells += [cell({k: ve[k] - rv[k] for k in ks}), cell({k: vm[k] - rm[k] for k in ks if k in vm and k in rm})]
            out.append(f'| {l} | {rf} | ' + ' | '.join(cells) + ' |')
    out += _ablation_per_unit(FO, REC, prop, recm, rows, mode)
    if keep_f: out[0] += f' -- held-out {"routes" if mode == "route" else "locations"}: {", ".join(sorted(keep_f))}'
    open(os.path.join(a.out, 'ablation', f'ablation{sfx}.md'), 'w').write('\n'.join(out) + '\n')
    open(os.path.join(a.out, 'ablation', f'ablation{sfx}.csv'), 'w').write('\n'.join(csv) + '\n')
    print('\n'.join(out))


def _ablation_per_unit(FO, REC, prop, recm, rows, mode):
    """Every variant that was run on more than one held-out unit (all eleven routes), unit by unit, against the proposed
    model: MAE and error reduction over the unit's jammed common windows (pooled over seeds), the paired difference per test
    recording, and on the clean windows the false-alarm rate and the MAE after the pipeline (a false alarm applies a correction)."""
    P = 'JaGNet (proposed)'; pf = FO.get(P, {})
    if len(pf) < 2 or not prop: return []
    unit = 'route' if mode == 'route' else 'location'
    out = ['', f'## Per held-out {unit}: variant against the proposed model', '',
           f'MAE and R over the {unit}\'s jammed common windows and the seeds; difference = variant minus proposed per test recording '
           '(positive = the variant has the larger error); clean windows: false-alarm rate and MAE raw / after the proposed / after the '
           'variant (a false alarm applies the correction to a clean fix).', '']
    for label, _ in rows:
        if label == P or label not in FO: continue
        common = [f for f in sorted(pf) if f in FO[label]]
        if len(common) < 2: continue
        vm = recm(REC[label]); V = FO[label]
        out += [f'### {label}', '', f'| {unit} | raw MAE | MAE proposed / variant | R (%) proposed / variant | variant - proposed per test '
                'recording | false alarm proposed / variant | clean MAE raw / proposed / variant |', '|---|---|---|---|---|---|---|']
        for f in common:
            a_, b_ = pf[f], V[f]
            if not a_['raw'] or not b_['err']: continue
            raw, mp_, mv = np.mean(a_['raw']), np.mean(a_['err']), np.mean(b_['err'])
            dd = [vm[k] - prop[k] for k in vm if k in prop and k[0] == f]
            fa = lambda s: 100 * s['fa'] / max(1, s['clean'])
            cl = (f"{np.mean(a_['craw']):.1f} / {np.mean(a_['cerr']):.1f} / {np.mean(b_['cerr']):.1f}" if a_['craw'] and b_['cerr'] else '-')
            out.append(f'| {f} | {raw:.1f} | {mp_:.1f} / {mv:.1f} | {100 * (1 - mp_ / raw):.1f} / {100 * (1 - mv / raw):.1f} | '
                       f'{_paired(dd)} | {fa(a_):.1f} / {fa(b_):.1f}% | {cl} |')
        dd = {k: vm[k] - prop[k] for k in vm if k in prop and k[0] in common}
        rp = [100 * (1 - np.mean(pf[f]['err']) / np.mean(pf[f]['raw'])) for f in common if pf[f]['raw']]
        rv = [100 * (1 - np.mean(V[f]['err']) / np.mean(pf[f]['raw'])) for f in common if pf[f]['raw'] and V[f]['err']]
        out += [f'| all {len(common)} {unit}s | | | mean R {np.mean(rp):.1f} / {np.mean(rv):.1f} | {_paired_c(dd, unit)} | | |', '']
    return out


# ===================================================================================== transfer experiments
# cmd 'transfer' trains with the settings of the main run in --out and writes to <out>/transfer/; 'transfer-report' scores.
#   route   new route: trained on the other routes and tested on the held-out route's test run (Section VI-D), and trained
#           from scratch on k calibration recordings of the route (Table VII)
#   jammer  one jammer type (CW, 3CW, FM) or the strongest / weakest power (-45 / -70 dBm) left out of training (Table VIII)
TPFX = ('xr:', 'lojo:', 'lopo:')
HELD_PW = ('-45', '-70')


def cal_route(k, trn):
    """Calibration set of k recordings of the new route, taken from its training runs: (runs, conditions or None = all 19)."""
    trn = sorted(trn)
    if k == 4: return {trn[0]}, {'NONE', 'CW-45', '3CW-45', 'FM-45'}
    if k == 10: return {trn[0]}, {'NONE'} | {j + p for j in JAMS for p in ('-45', '-55', '-65')}
    if k % len(CLS_FULL) == 0 and 1 <= k // len(CLS_FULL) <= len(trn): return set(trn[:k // len(CLS_FULL)]), None
    raise ValueError(f'calibration size {k}: use 4, 10 or 19 x n with n <= {len(trn)} (training runs per condition)')


def tsplit(fold, name):
    """Splits of the transfer experiments -> (train, validation, test).
    xr:<route>                  train/validation runs of the other routes, test run of <route>
    xr:<route>:sc:<k>           k calibration recordings of <route>, validated on the same conditions of its validation run
    lojo:<fold>:<CW|3CW|FM>     main split of <fold> without that jammer type in training and validation
    lopo:<fold>:<-45|-70>       main split of <fold> without that power in training and validation"""
    keep, runs, p = keep_fn(name), CACHE['runs'], fold.split(':')
    trn, van, ten = route_split(); bykey = lambda r: (r['cond'], r['run'])
    if p[0] == 'xr':
        R = p[1]; oth = [s for s in sites_sorted() if s != R]
        te = sorted([r for r in runs if r['site'] == R and r['run'] in ten], key=bykey)
        if len(p) == 2:
            return ([r for r in runs if r['site'] in oth and r['run'] in trn and keep(r)],
                    [r for r in runs if r['site'] in oth and r['run'] in van and keep(r)], te)
        cr, cc = cal_route(int(p[3]), trn)
        inc = lambda r: r['site'] == R and (cc is None or r['cond'] in cc) and keep(r)
        return [r for r in runs if inc(r) and r['run'] in cr], [r for r in runs if inc(r) and r['run'] in van], te
    out = held_fn(p[0], p[2]); k2 = lambda r: keep(r) and not out(r['cond'])
    if CACHE.get('mode') == 'route':
        rr = [r for r in runs if r['site'] == p[1]]
        return ([r for r in rr if r['run'] in trn and k2(r)], [r for r in rr if r['run'] in van and k2(r)],
                sorted([r for r in rr if r['run'] in ten], key=bykey))
    return _lolo(p[1], k2)


def held_fn(kind, what):
    """Conditions left out of training: a jammer type (lojo) or a power level (lopo)."""
    if kind == 'lojo': return lambda c: c != 'NONE' and c.rstrip('-0123456789') == what
    return lambda c: c != 'NONE' and c.endswith(what)


def _tjob(spec, path):
    seed, fold, name = spec; t0 = time.time()
    tr, va, te = tsplit(fold, name)
    kind = name if name.startswith('base2_') else 'multi'
    if not tr or not va or not te:
        np.savez(path, empty=True); return spec, 'no training, validation or test data', 0.0
    model, sc, best, ep = train(kind, tr, va, CLS_FULL, zlib.crc32(f'{seed}|{fold}|{name}'.encode()), CFG['cor_rec'])
    pred = infer('multi', model, sc, te, CFG['cor_rec'], CLS_FULL)
    tmp = path[:-4] + '.tmp.npz'
    np.savez(tmp, pred=pred, best=best, epochs=ep, classes=np.array(CLS_FULL), n_train=len(tr), n_val=len(va))
    os.replace(tmp, path)
    return spec, f'epochs {ep} best-val {best:.3f}', time.time() - t0


def transfer(a):
    """Transfer experiments with exactly the settings of the main run in --out (read from its config.json)."""
    import multiprocessing as mp
    mc = os.path.join(a.out, 'config.json')
    if not os.path.exists(mc): sys.exit(f'{mc} not found: run the main experiment in {a.out} first')
    cfg = json.load(open(mc)); cfg['out'] = os.path.join(a.out, 'transfer')
    cfg.update(threads=a.threads, cache_md5=cache_md5(a.out))
    if a.device != 'auto': cfg['device'] = a.device
    cache = pickle.load(open(os.path.join(a.out, 'cache.pkl'), 'rb')); route = cache.get('mode') == 'route'
    B = sorted(cache['sites'])
    exps = a.exp.split(',') if a.exp else (['route', 'jammer'] if route else ['jammer'])
    bad = [e for e in exps if e not in ('route', 'jammer') or (not route and e != 'jammer')]
    if bad: sys.exit(f'--exp {",".join(bad)} not available for this {"route" if route else "static"} cache (routes: route,jammer; static: jammer)')
    names = (a.models or 'multi').split(',')
    bad = [n for n in names if n not in MODELS or not (n == 'multi' or n.startswith('base2_'))]
    if bad: sys.exit(f'--models {",".join(bad)}: use multi or base2_<name>')
    trn = {int(x) for x in cfg.get('route_split', '1,2,3/4/5').split('/')[0].split(',') if x}
    ks = [int(x) for x in a.ks.split(',') if x]
    for k in ks: cal_route(k, trn)
    croutes = [r for r in a.calib_routes.split(',') if r]
    if 'route' in exps and any(r not in B for r in croutes):
        sys.exit(f'--calib-routes {",".join(r for r in croutes if r not in B)} not among the routes {", ".join(B)}')
    os.makedirs(os.path.join(cfg['out'], 'jobs'), exist_ok=True)
    lk = os.path.join(cfg['out'], 'cache.pkl')
    if not os.path.lexists(lk):
        try: os.symlink(os.path.abspath(os.path.join(a.out, 'cache.pkl')), lk)
        except FileExistsError: pass                                      # created by a parallel transfer process
        except OSError:
            import shutil; shutil.copy(os.path.join(a.out, 'cache.pkl'), lk)
    check_config(cfg['out'], cfg, a.force); write_json(os.path.join(cfg['out'], 'config.json'), cfg)
    S = range(a.seed_from, a.seeds); specs = []
    if 'route' in exps:
        specs += [(s, f'xr:{R}', n) for n in names for s in S for R in B]
        specs += [(s, f'xr:{R}:sc:{k}', n) for n in names for s in S for R in croutes for k in ks]
    if 'jammer' in exps:
        specs += [(s, f'lojo:{f}:{t}', n) for n in names for s in S for f in B for t in JAMS]
        specs += [(s, f'lopo:{f}:{pw}', n) for n in names for s in S for f in B for pw in HELD_PW]
    ctx = mp.get_context('spawn'); q = ctx.Queue()
    for i in range(a.workers): q.put(i)
    log = open(os.path.join(cfg['out'], 'run.log'), 'a'); failed = 0
    print(f'{len(specs)} jobs on {a.workers} workers, experiments {",".join(exps)}, models {",".join(names)}', flush=True)
    with ctx.Pool(a.workers, initializer=_init, initargs=(cfg, q)) as pool:
        t0, done = time.time(), 0
        for spec, msg, dt in pool.imap_unordered(job, specs):
            done += 1; el = time.time() - t0; failed += msg.startswith('FAILED')
            line = (f'[{done}/{len(specs)} {el / 60:6.1f} min, eta {el / done * (len(specs) - done) / 60:6.1f} min] '
                    f'seed {spec[0]} {spec[1]:44s} {spec[2]:13s} {msg} ({dt:.0f}s)')
            print(line, flush=True); log.write(line + '\n'); log.flush()
    print(f'done: {failed} jobs failed' + (' -> rerun the same command' if failed else ''), flush=True)


def _werr(jd, seed, fold, name, te):
    """Finished job -> {(site, file, window start): (run, uncorrected cm, corrected cm, predicted class or None)};
    two-head models correct only windows they classify as jammed."""
    p = os.path.join(jd, f's{seed}__{fold}__{name}.npz')
    if not os.path.exists(p): return None
    z = np.load(p, allow_pickle=True)
    if 'pred' not in z.files: return None
    pr = z['pred']; meta = [(r, s0) for r in te for s0 in wstarts(len(r['itow']))]
    if len(pr) != len(meta):
        print(f'  ! {os.path.basename(p)}: {len(pr)} predictions for {len(meta)} windows -> skipped'); return None
    cls = np.array(CLS_FULL)[pr[:, 2:].argmax(1)] if pr.shape[1] > 2 else None
    out = {}
    for i, (r, s0) in enumerate(meta):
        y = r['tgt'][s0 + WIN - 1].astype(np.float64); c = None if cls is None else str(cls[i])
        corr = pr[i, :2] if c is None or c != 'NONE' else np.zeros(2)
        out[(r['site'], r['info']['file'], s0)] = (r, 100 * math.hypot(*y), 100 * math.hypot(*(y - corr)), c)
    return out


def _summ(W, sel):
    """Jammed windows of W whose run passes sel -> uncorrected / corrected mean error (cm), detection, jammer type correct;
    unjammed windows -> false detection."""
    v = [x for x in W.values() if x[0]['cond'] != 'NONE' and sel(x[0])]
    cl = [x for x in W.values() if x[0]['cond'] == 'NONE' and sel(x[0])]
    two = any(x[3] is not None for x in W.values()); ty = lambda c: c.rstrip('-0123456789')
    tok = lambda x: x[3] != 'NONE' and ty(x[3]) == ty(x[0]['cond'])
    return dict(raw=np.mean([x[1] for x in v]) if v else np.nan, err=np.mean([x[2] for x in v]) if v else np.nan,
                det=np.mean([x[3] != 'NONE' for x in v]) if v and two else np.nan,
                type=np.mean([tok(x) for x in v]) if v and two else np.nan,
                w5=np.mean([tok(x) and abs(int(x[3][-3:]) - int(x[0]['cond'][-3:])) <= 5 for x in v]) if v and two else np.nan,
                exact=np.mean([x[3] == x[0]['cond'] for x in v]) if v and two else np.nan,
                fa=np.mean([x[3] != 'NONE' for x in cl]) if cl and two else np.nan)


def _paired_ident(PI, MOD, CLN):
    """Table II: identification over all powers per two-head model. Per test recording, the share (%) of its jammed windows
    detected / with the jammer type / type and power within 5 dB / exact setting, seeds averaged; each model is compared with the
    model of the highest pooled share by a 95% bootstrap CI of the paired difference (10 000 resamples over the recordings)."""
    if len(MOD) < 2: return []
    recs = sorted(rk for rk, v in PI.items() if all(v.get(k) for k in MOD))
    def boot(d):
        d = np.asarray(d, float)
        lo, hi = np.percentile(d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])
        return float(d.mean()), float(lo), float(hi)
    lines = ['', '## Paired comparison of the identification over all powers: two-head models', '',
             'Pooled share: % of the jammed test windows, pooled over the recordings and seeds (as the identification table). Per test '
             'recording, the share with the seeds averaged is compared with that of the model with the highest pooled share: '
             'Δ = model minus highest (percentage points), mean over the recordings with a 95% bootstrap CI (10 000 resamples over '
             'the recordings). Bold: the highest, or a CI whose upper bound is at least 0 (not significantly below the highest).', '',
             '| metric | recordings | classifier | pooled share | Δ to highest [95% CI] | bold |', '|---|---|---|---|---|---|']
    for k, lab in [('det', 'detected'), ('type', 'jammer type'), ('w5', 'type right & within 5 dB'), ('exact', 'exact setting')]:
        pooled = {m: 100.0 * sum(c[k] for rk in recs for c in PI[rk][m].values()) / max(1, sum(c['n'] for rk in recs for c in PI[rk][m].values()))
                  for m in MOD}
        best = max(MOD, key=lambda m: pooled[m])
        share = {m: np.array([np.mean([100.0 * c[k] / c['n'] for c in PI[rk][m].values() if c['n']]) for rk in recs]) for m in MOD}
        for m in MOD:
            d = (0.0, 0.0, 0.0) if m == best else boot(share[m] - share[best])
            lines.append(f'| {lab} | {len(recs)} | {CLN[m]} | {pooled[m]:.1f}% | {d[0]:.2f} [{d[1]:.2f}, {d[2]:.2f}] | '
                         f'{"yes" if m == best or d[2] >= 0 else "no"} |')
    return lines


def _paired_cells(PR, RC, MOD, route, out):
    """Tables IV and VI: per jamming setting (static) or per route, the MAE of each two-head model over its jammed test recordings
    (seeds averaged per recording), the lowest MAE, the models whose paired difference to the lowest has a 95% bootstrap CI
    including 0 (ties), and each baseline minus JaGNet with its CI. Writes <out>/paired_cells.csv; returns report lines."""
    if len(MOD) < 2: return []
    rv = lambda d: float(np.mean([np.mean(x) for x in d.values() if x])) if any(d.values()) else np.nan
    def boot(d):
        d = np.asarray(d, float); d = d[np.isfinite(d)]
        if len(d) < 3: return (float(d.mean()) if len(d) else np.nan, np.nan, np.nan)
        lo, hi = np.percentile(d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])
        return float(d.mean()), float(lo), float(hi)
    grp = defaultdict(list)
    for rk, v in PR.items():
        if RC.get(rk, 'NONE') != 'NONE' and all(v.get(k) for k in MOD): grp[rk[0] if route else RC[rk]].append(rk)
    TY = {'CW': 0, '3CW': 1, 'FM': 2}
    key = (lambda g: g) if route else (lambda g: (TY.get(g.rstrip('-0123456789'), 9), -int(g[-3:])))
    unit = 'route' if route else 'setting'
    lines = ['', f'## Paired comparison per {unit}: two-head models', '',
             f'Per {unit}: MAE (cm) over its jammed test recordings (seeds averaged per recording). Tied: models whose paired '
             'difference to the lowest MAE has a 95% bootstrap CI (10 000 resamples over the recordings) that includes 0. '
             'Columns Δ: baseline minus JaGNet, positive = JaGNet lower; + / - = CI entirely above / below 0.', '',
             f'| {unit} | recordings | ' + ' | '.join(MOD) + ' | lowest | tied with the lowest | '
             + ' | '.join(f'Δ {k} [95% CI]' for k in MOD[1:]) + ' |', '|---|---|' + '---|' * (2 * len(MOD) + 1)]
    rows = ['group,model,recordings,mae,lowest,d_lowest,lo_lowest,hi_lowest,tied,d_jagnet,lo_jagnet,hi_jagnet']
    tally = defaultdict(Counter); order = sorted(grp, key=key)
    for g in order:
        M = {k: np.array([rv(PR[rk][k]) for rk in grp[g]]) for k in MOD}
        mae = {k: float(np.nanmean(M[k])) for k in MOD}; lo_k = min(MOD, key=lambda k: mae[k])
        db = {k: (0.0, 0.0, 0.0) if k == lo_k else boot(M[k] - M[lo_k]) for k in MOD}
        tied = [k for k in MOD if k == lo_k or db[k][1] <= 0]
        dj = {k: boot(M[k] - M['multi']) for k in MOD[1:]}
        for k in MOD[1:]: tally[k]['lower' if dj[k][1] > 0 else 'higher' if dj[k][2] < 0 else 'same'] += 1
        tally['multi']['lowest'] += lo_k == 'multi'; tally['multi']['tied'] += 'multi' in tied
        mark = lambda x: ' +' if x[1] > 0 else ' -' if x[2] < 0 else ''
        lines.append(f'| {g} | {len(grp[g])} | ' + ' | '.join(f'{mae[k]:.1f}' for k in MOD) + f' | {lo_k} | {", ".join(tied)} | '
                     + ' | '.join(f'{dj[k][0]:.1f} [{dj[k][1]:.1f}, {dj[k][2]:.1f}]{mark(dj[k])}' for k in MOD[1:]) + ' |')
        for k in MOD:
            rows.append(f'{g},{k},{len(grp[g])},{mae[k]:.3f},{lo_k},{db[k][0]:.3f},{db[k][1]:.3f},{db[k][2]:.3f},{int(k in tied)},'
                        + (','.join(f'{x:.3f}' for x in dj[k]) if k in dj else ',,'))
    lines += ['', f'JaGNet has the lowest MAE in {tally["multi"]["lowest"]}/{len(order)} {unit}s and is tied with the lowest in '
              f'{tally["multi"]["tied"]}/{len(order)}.', '',
              '| baseline | JaGNet significantly lower | no significant difference | JaGNet significantly higher |', '|---|---|---|---|']
    lines += [f'| {k} | {tally[k]["lower"]} | {tally[k]["same"]} | {tally[k]["higher"]} |' for k in MOD[1:]]
    open(os.path.join(out, 'paired_cells.csv'), 'w').write('\n'.join(rows) + '\n')
    return lines


def _cluster(dd):
    """Paired differences {(cluster, recording): d} -> (95% bootstrap CI over clusters, two-sided sign-flip p over the cluster
    means (exact for <= 16 clusters), clusters with a positive mean, clusters). Recordings of one location or route share
    its geometry, so the cluster, not the recording, is the independent unit."""
    by = defaultdict(list)
    for k, v in dd.items():
        if np.isfinite(v): by[k[0]].append(v)
    if len(by) < 2: return None
    cl = list(by); n = np.array([len(by[c]) for c in cl], float); m = np.array([np.mean(by[c]) for c in cl])
    rng = np.random.default_rng(0); idx = rng.integers(0, len(cl), (10000, len(cl)))
    lo, hi = np.percentile((m[idx] * n[idx]).sum(1) / n[idx].sum(1), [2.5, 97.5])
    J = len(m); obs = abs(m.mean())
    if J <= 16:
        sg = ((np.arange(2 ** J)[:, None] >> np.arange(J)[None, :]) & 1) * 2 - 1
    else:
        sg = rng.choice([-1, 1], (20000, J))
    pv = float(np.mean(np.abs((sg * m).mean(1)) >= obs - 1e-12))
    return lo, hi, pv, int((m > 0).sum()), J


def _paired_c(dd, unit, u='cm'):
    """_paired over recordings plus the cluster-level CI and sign-flip p (see _cluster); u = unit of the differences."""
    s = _paired(list(dd.values()), u); c = _cluster(dd)
    if not s or c is None: return s
    return s + f'; over {unit}s: [{c[0]:.1f}, {c[1]:.1f}], sign-flip p = {c[2]:.3f}, positive on {c[3]}/{c[4]} {unit}s'


def _paired(d, u='cm'):
    """Mean of paired differences (unit u), 95% bootstrap interval over recordings (10 000 resamples), Wilcoxon signed-rank p."""
    d = np.asarray([x for x in d if np.isfinite(x)], float)
    if len(d) < 3: return ''
    lo, hi = np.percentile(d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1), [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon; pv = float(wilcoxon(d).pvalue)
    except Exception:
        pv = math.erfc(abs(d.mean() / (d.std(ddof=1) / math.sqrt(len(d)))) / math.sqrt(2)) if d.std(ddof=1) > 0 else float('nan')
    return f'{d.mean():.1f} {u} [{lo:.1f}, {hi:.1f}], p = {pv:.1e}, positive on {int((d > 0).sum())}/{len(d)} recordings'


def transfer_report(a):
    """Section VI-D (new routes), Table VII (calibration on a new route) and Table VIII (jammer type or power left out)."""
    tdir = os.path.join(a.out, 'transfer'); cfg = json.load(open(os.path.join(tdir, 'config.json'))); cfg['out'] = tdir
    _init(cfg); route = CACHE.get('mode') == 'route'; B = sites_sorted()
    tjd, mjd = os.path.join(tdir, 'jobs'), os.path.join(a.out, 'jobs')
    jobs = defaultdict(set)                                                  # (fold, model) -> seeds finished
    for f in os.listdir(tjd):
        if f.endswith('.npz') and not f.endswith('.tmp.npz'):
            s, fo, nm = f[:-4].split('__'); jobs[(fo, nm)].add(int(s[1:]))
    names = sorted({nm for _, nm in jobs}, key=lambda n: (n != 'multi', n))
    TE, MW = {}, {}
    def te_t(fold, nm):
        if (fold, nm) not in TE: TE[(fold, nm)] = tsplit(fold, nm)[2]
        return TE[(fold, nm)]
    def tw(fold, nm, s): return _werr(tjd, s, fold, nm, te_t(fold, nm))
    def mw(fold, nm, s):                                                     # main-run model of the same fold (reference)
        if (fold, nm, s) not in MW:
            if ('main', fold) not in TE: TE[('main', fold)] = split(fold, nm)[2]
            MW[(fold, nm, s)] = _werr(mjd, s, fold, nm, TE[('main', fold)])
        return MW[(fold, nm, s)]
    f1 = lambda v: '' if v is None or not np.isfinite(v) else f'{v:.1f}'
    pc = lambda v: '' if v is None or not np.isfinite(v) else f'{100 * v:.1f}%'
    red = lambda raw, err: 100 * (1 - err / raw) if np.isfinite(raw) and np.isfinite(err) and raw else np.nan
    def mean_over(seeds, fn):                                                # mean of a per-seed dict of numbers
        vals = [fn(s) for s in seeds]; vals = [v for v in vals if v is not None]
        return {k: float(np.nanmean([v[k] for v in vals])) if vals and np.isfinite([v[k] for v in vals]).any() else np.nan
                for k in (vals[0] if vals else {})}
    L = ['# Transfer experiments', '',
         f'Settings of the main run in `{a.out}` (receiver input {cfg.get("cor_rec")}, hidden {cfg.get("hidden")}). Error = Euclidean '
         'error (cm) of the jammed test windows, mean over seeds; R = 1 - corrected / uncorrected mean error. The models correct a '
         'window only when they classify it as jammed.', '']
    csv = ['section,model,unit,item,uncorrected_cm,reference_cm,model_cm,R_reference,R_model,detected,false_detection,n_seeds']
    hdr = len(L)
    for nm in names:
        # ------------------------------------------------------------------------------- new route (Section VI-D)
        zs = [R for R in B if (f'xr:{R}', nm) in jobs]
        if zs and nm == 'multi':
            L += [f'## New route: trained on the other {len(B) - 1} routes, tested on the held-out route (Section VI-D)', '',
                  'Within route = the main-run model of the route (trained on its own runs). Test = the route\'s test run. Detected and '
                  'jammer type: % of the jammed windows, false detection: % of the unjammed windows.', '',
                  '| route | uncorrected (cm) | within route (cm) | R within (%) | new route (cm) | R new route (%) | detected | '
                  'false detection | jammer type within | jammer type new route | seeds |', '|' + '---|' * 11]
            T = []
            for R in zs:
                sd = sorted(jobs[(f'xr:{R}', nm)]); sel = lambda r, R=R: r['site'] == R
                z = mean_over(sd, lambda s: _summ(W, sel) if (W := tw(f'xr:{R}', nm, s)) else None)
                m = mean_over(sd, lambda s: _summ(W, sel) if (W := mw(R, nm, s)) else None)
                if not z: continue
                T.append((z['raw'], m.get('err', np.nan), z['err'], z['det'], z['fa'], m.get('type', np.nan), z['type']))
                L.append(f"| {R} | {f1(z['raw'])} | {f1(m.get('err'))} | {f1(red(z['raw'], m.get('err', np.nan)))} | {f1(z['err'])} | "
                         f"{f1(red(z['raw'], z['err']))} | {pc(z['det'])} | {pc(z['fa'])} | {pc(m.get('type'))} | {pc(z['type'])} | {len(sd)} |")
                csv.append(f"new_route,{nm},{R},,{z['raw']:.2f},{m.get('err', np.nan):.2f},{z['err']:.2f},"
                           f"{red(z['raw'], m.get('err', np.nan)):.2f},{red(z['raw'], z['err']):.2f},{z['det']:.4f},{z['fa']:.4f},{len(sd)}")
            if T:
                t = np.array(T, float); mr = np.nanmean(t, 0)
                L += [f'| **mean** | {f1(mr[0])} | {f1(mr[1])} | {f1(red(mr[0], mr[1]))} | {f1(mr[2])} | {f1(red(mr[0], mr[2]))} | '
                      f'{pc(mr[3])} | {pc(mr[4])} | {pc(mr[5])} | {pc(mr[6])} |  |', '']
        # ------------------------------------------------------------------------------- calibration on the new route (Table VII)
        cal = sorted({(fo.split(':')[1], int(fo.split(':')[3])) for fo, n in jobs if n == nm and fo.startswith('xr:') and fo.count(':') == 3})
        for R in sorted({c[0] for c in cal}):
            ks = sorted({k for r_, k in cal if r_ == R}); sel = lambda r, R=R: r['site'] == R
            allseeds = sorted(set().union(*[v for (fo, n), v in jobs.items() if n == nm and fo.startswith(f'xr:{R}')]))
            def rstat(fold, src='t'):
                sd = sorted(jobs.get((fold, nm), set())) if src == 't' else allseeds
                vals = []
                for s in sd:
                    W = tw(fold, nm, s) if src == 't' else mw(R, nm, s)
                    if W: d = _summ(W, sel); vals.append(red(d['raw'], d['err']))
                vals = [v for v in vals if np.isfinite(v)]
                return (np.mean(vals), len(vals)) if vals else (np.nan, 0)
            L += [f'## Calibration on the new route {R} ({nm}, Table VII)', '',
                  'Model trained from scratch on k recordings of the route (4 = no jamming + each jammer at -45 dBm of its first training '
                  'run; 10 = no jamming + each jammer at -45/-55/-65 dBm; 19 x n = every condition of its first n training runs), early '
                  'stopping on the same conditions of the route\'s validation run. k = 0: the model of the other routes. Last row: the '
                  'main-run model of the route, which also has the validation repetition. R: mean over seeds.', '',
                  '| k | R (%) |', '|---|---|']
            L.append(f'| 0 | {f1(rstat(f"xr:{R}")[0])} |')
            for k in ks:
                r_ = rstat(f'xr:{R}:sc:{k}'); L.append(f'| {k} | {f1(r_[0])} |')
                csv.append(f'calibration,{nm},{R},k={k},,,,,{r_[0]:.2f},,,{r_[1]}')
            L += [f'| {len(CLS_FULL) * len(route_split()[0])} with the validation repetition (main run) | {f1(rstat(None, "m")[0])} |', '']
        # ------------------------------------------------------------------------------- jammer type / power left out (Table VIII)
        held = [(t, w) for t, w in [('lojo', j) for j in JAMS] + [('lopo', p) for p in HELD_PW]
                if any((f'{t}:{f}:{w}', nm) in jobs for f in B)]
        if held:
            L += [f'## Jammer type or power left out of training ({nm}, {"routes" if route else "static locations"}, Table VIII)', '',
                  'Windows of the left-out setting at every held-out ' + ('route' if route else 'location') + '. With = the main-run model '
                  '(trained with it), without = trained without it. Ratio = R without / R with. Detected: % of the windows of the left-out '
                  'setting that the model trained without it classifies as jammed.', '',
                  '| left out | R with (%) | R without (%) | ratio | detected |', '|---|---|---|---|---|']
            for t, w in held:
                out = held_fn(t, w); U = []
                for f in B:
                    fold = f'{t}:{f}:{w}'; sd = sorted(jobs.get((fold, nm), set()))
                    if not sd: continue
                    sel = lambda r, f=f: r['site'] == f and out(r['cond'])
                    u = mean_over(sd, lambda s: _summ(W, sel) if (W := tw(fold, nm, s)) else None)
                    m = mean_over(sd, lambda s: _summ(W, sel) if (W := mw(f, nm, s)) else None)
                    if not u: continue
                    U.append((u['raw'], m.get('err', np.nan), u['err'], u['det']))
                    csv.append(f"left_out_{w},{nm},{f},{t},{u['raw']:.2f},{m.get('err', np.nan):.2f},{u['err']:.2f},"
                               f"{red(u['raw'], m.get('err', np.nan)):.2f},{red(u['raw'], u['err']):.2f},{u['det']:.4f},,{len(sd)}")
                if not U: continue
                u = np.nanmean(np.array(U, float), 0); Rw, Ro = red(u[0], u[1]), red(u[0], u[2])
                lab = f'{w} (jammer type)' if t == 'lojo' else f'{w} dBm, all jammers'
                L.append(f"| {lab} | {f1(Rw)} | {f1(Ro)} | {'' if not (np.isfinite(Rw) and np.isfinite(Ro) and Rw) else f'{Ro / Rw:.2f}'} | {pc(u[3])} |")
            L.append('')
    if len(L) == hdr: sys.exit(f'no finished transfer jobs in {tjd}')
    open(os.path.join(tdir, 'transfer.md'), 'w').write('\n'.join(L) + '\n')
    open(os.path.join(tdir, 'transfer.csv'), 'w').write('\n'.join(csv) + '\n')
    print('\n'.join(L))


# ===================================================================================== railway accuracy (Section VI-C)
# Reference: EUSPA (2025) Report on Rail User Needs and Requirements, at most 2.5 m on each axis at 95% of the time for the
# absolute train position. Only the accuracy is evaluated here, not the integrity.


def _track_frame(r):
    """Unit vector (north, east) of the true direction of travel at every epoch of a route run, from the true positions
    (reported position minus deviation), central differences; epochs slower than 1 m/s take the nearest moving epoch's
    direction (a stopped train keeps its track direction)."""
    if '_u' in r: return r['_u']
    cl = math.cos(math.radians(float(np.mean(r['rec'][:, 0])))); n = len(r['itow'])
    tn = r['rec'][:, 0] * MPD - r['tgt'][:, 0]; te = r['rec'][:, 1] * MPD * cl - r['tgt'][:, 1]; t = r['itow'] / 1000.0
    i1, i0 = np.minimum(np.arange(n) + 1, n - 1), np.maximum(np.arange(n) - 1, 0)
    dn, de = tn[i1] - tn[i0], te[i1] - te[i0]; dist = np.hypot(dn, de)
    u = np.c_[dn, de] / np.maximum(dist, 1e-9)[:, None]; mv = np.where(dist / np.maximum(t[i1] - t[i0], 1e-3) >= 1.0)[0]
    if len(mv):
        k = np.arange(n); nx = mv[np.clip(np.searchsorted(mv, k), 0, len(mv) - 1)]; pv = mv[np.clip(np.searchsorted(mv, k, side='right') - 1, 0, len(mv) - 1)]
        u = u[np.where(np.abs(pv - k) <= np.abs(nx - k), pv, nx)]
    r['_u'] = u
    return u


def _decomp(r, s0, corr):
    """Window error (m) at its target epoch: horizontal, |along-track|, |cross-track| relative to the true direction of travel."""
    i = s0 + WIN - 1; e = r['tgt'][i].astype(np.float64) - corr; u = _track_frame(r)[i]
    return math.hypot(*e), abs(e[0] * u[0] + e[1] * u[1]), abs(-e[0] * u[1] + e[1] * u[0])


def rail_report(a):
    """Section VI-C: error of the jammed windows of the railway routes, uncorrected and after JaGNet, horizontal and along and
    across the true direction of travel."""
    cfg = json.load(open(os.path.join(a.out, 'config.json'))); cfg['out'] = a.out; _init(cfg)
    if CACHE.get('mode') != 'route': sys.exit('rail-report needs the route results folder, e.g. --out results/routes')
    pats = [x for x in a.rail_glob.split(',') if x]
    R = [s for s in sites_sorted() if any(fnmatch.fnmatch(s, p_) for p_ in pats)]
    if not R: sys.exit(f'no routes match --rail-glob {a.rail_glob!r}')
    mjd = os.path.join(a.out, 'jobs')
    seeds = sorted({int(f.split('__')[0][1:]) for f in os.listdir(mjd) if f.endswith('__multi.npz')})
    G = defaultdict(list)                                                    # case -> [(horizontal, along, cross)]
    def preds(seed, fold, te):
        p = os.path.join(mjd, f's{seed}__{fold}__multi.npz')
        if not os.path.exists(p): return []
        z = np.load(p, allow_pickle=True)
        if 'pred' not in z.files: return []
        meta = [(r, s0) for r in te for s0 in wstarts(len(r['itow']))]; pr = z['pred']
        if len(pr) != len(meta): print(f'  ! {os.path.basename(p)}: {len(pr)} predictions for {len(meta)} windows -> skipped'); return []
        cls = np.array(CLS_FULL)[pr[:, 2:].argmax(1)]
        return [(r, s0, pr[i, :2] if cls[i] != 'NONE' else np.zeros(2)) for i, (r, s0) in enumerate(meta)]
    for rt in R:
        te = split(rt, 'multi')[2]                                  # test run of the route
        for r in te:
            if r['cond'] == 'NONE': continue
            for s0 in wstarts(len(r['itow'])): G['jammed: uncorrected'].append(_decomp(r, s0, np.zeros(2)))
        for seed in seeds:
            for r, s0, c in preds(seed, rt, te):
                if r['cond'] != 'NONE': G['jammed: JaGNet'].append(_decomp(r, s0, c))
    L = ['# Railway accuracy (Section VI-C)', '',
         f'Routes: {", ".join(R)} (test run). Error of each jammed 10-s window at its last epoch, in metres: horizontal, and its '
         'components along and across the true direction of travel (from the true trajectory; a stopped train keeps its last '
         f'direction). The JaGNet row pools the windows of all seeds ({len(seeds)}). Reference: EUSPA (2025), at most 2.5 m on each '
         'axis at 95% of the time for the absolute train position (accuracy only, not integrity).', '',
         '| case | windows | mean horizontal (m) | 95th percentile along-track (m) | 95th percentile cross-track (m) |', '|---|---|---|---|---|']
    csv = ['case,windows,horizontal_mean,along_p95,cross_p95']
    for c in ('jammed: uncorrected', 'jammed: JaGNet'):
        if not G.get(c): continue
        x = np.array(G[c], float).reshape(-1, 3)
        v = (len(x), x[:, 0].mean(), float(np.percentile(x[:, 1], 95)), float(np.percentile(x[:, 2], 95)))
        L.append(f'| {c} | {v[0]} | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f} |'); csv.append(f'"{c}",{v[0]},{v[1]:.4f},{v[2]:.4f},{v[3]:.4f}')
    open(os.path.join(a.out, 'rail.md'), 'w').write('\n'.join(L) + '\n'); open(os.path.join(a.out, 'rail.csv'), 'w').write('\n'.join(csv) + '\n')
    print('\n'.join(L))


# ===================================================================================== receiver's own interference flag
def _mon_rf(path):
    """UBX-MON-RF of the first RF block (L1): (iTOW of the preceding NAV-PVT, jammingState 0 unknown/1 ok/2 warning/3 critical)."""
    last, out = None, []
    try: data = open(path, 'rb').read()
    except OSError: return path, np.zeros((0, 2))
    for cls, mid, p in iter_ubx(data):
        if cls == 0x01 and mid == 0x07 and len(p) >= 92: last = struct.unpack_from('<I', p, 0)[0]
        elif cls == 0x0A and mid == 0x38 and len(p) >= 28 and last is not None: out.append((last, p[5] & 0x03))
    return path, np.array(out, float).reshape(-1, 2)


def indicator(a):
    """Table II, receiver monitor: share of the 10-s windows flagged by the receiver's own interference monitor; a window is
    flagged when any UBX-MON-RF message inside it reports jammingState warning or critical."""
    import multiprocessing as mp
    cache = pickle.load(open(os.path.join(a.out, 'cache.pkl'), 'rb'))
    paths = {os.path.basename(f): f for d, *_ in cache['sites'].values() for f in find_recordings(d)}
    runs = [r for r in cache['runs'] if r['info']['file'] in paths]
    with mp.get_context('spawn').Pool(a.workers) as pool:
        mon = dict(pool.map(_mon_rf, sorted({paths[r['info']['file']] for r in runs}), chunksize=4))
    win = defaultdict(list)                                              # jamming setting -> flags per window
    for r in runs:
        m = mon[paths[r['info']['file']]]
        if not len(m): continue
        for s0 in range(0, len(r['itow']) - WIN + 1, WIN):
            w = m[(m[:, 0] >= r['itow'][s0]) & (m[:, 0] <= r['itow'][s0 + WIN - 1])]
            if len(w): win[r['cond']].append(bool((w[:, 1] >= 2).any()))
    pct = lambda v: 100.0 * float(np.mean(v)) if v else float('nan')
    jw = [x for c, v in win.items() if c != 'NONE' for x in v]
    lines = ['# Receiver interference monitor (UBX-MON-RF jammingState, Table II)', '',
             f'{"Routes" if cache.get("mode") == "route" else "Locations"}: {", ".join(sorted(cache["sites"]))}. {len(runs)} recordings, '
             f'{sum(len(v) for v in win.values())} windows of {WIN} s. A window is flagged when any MON-RF message in it reports '
             'jammingState warning (2) or critical (3).', '',
             '| windows | flagged |', '|---|---|', f'| jammed, all | {pct(jw):.1f}% |']
    lines += [f'| {j}, all powers | {pct([x for p in PWRS for x in win.get(j + p, [])]):.1f}% |' for j in JAMS]
    lines.append(f'| unjammed (false positives) | {pct(win.get("NONE", [])):.1f}% |')
    if not mon or not any(len(v) for v in mon.values()): lines.append('No UBX-MON-RF messages found in the recordings.')
    open(os.path.join(a.out, 'indicator.md'), 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


# ===================================================================================== CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument('cmd', choices=['prep', 'selftest', 'run', 'report', 'all', 'ablation', 'ablation-report', 'indicator',
                                    'transfer', 'transfer-report', 'rail-report'])
    ap.add_argument('--data-root'); ap.add_argument('--out', default='results')
    ap.add_argument('--site-glob', default='*static*'); ap.add_argument('--sites-json')
    ap.add_argument('--gnss', default='G', help='constellations for satellite nodes, e.g. G (paper) or GEC')
    ap.add_argument('--sat-extra', default='', choices=['', 'sys', 'used', 'sys,used'],
                    help='prep: extra satellite node features: constellation one-hot (sys) and/or used in the fix (used, NMEA GSA)')
    ap.add_argument('--epoch-gnss', default='', help='prep: keep only epochs with a satellite of these constellations '
                    '(default: --gnss); G with --gnss GEC gives exactly the epochs and windows of the GPS-only runs')
    ap.add_argument('--labels', choices=['folder', 'meta'], default='folder',
                    help='jammer type/power from the folder + file name (default) or from each meta.json')
    ap.add_argument('--device', default='auto'); ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--threads', type=int, default=1, help='torch threads per worker')
    ap.add_argument('--seeds', type=int, default=10, help='run seeds --seed-from .. --seeds-1')
    ap.add_argument('--seed-from', type=int, default=0, help='first seed to run (lets a second process take other seeds)')
    ap.add_argument('--hidden', type=int, default=64)
    ap.add_argument('--bs-cor', type=int, default=1, help='batch size of the per-setting correctors (cor_)')
    ap.add_argument('--bs-pooled', type=int, default=16, help='batch size of multi, pooled and the baselines')
    ap.add_argument('--ep-cor', type=int, default=100); ap.add_argument('--pat-cor', type=int, default=10)
    ap.add_argument('--ep-pooled', type=int, default=60, help='maximum epochs of multi, pooled and the baselines')
    ap.add_argument('--pat-pooled', type=int, default=6, help='early-stopping patience of multi, pooled and the baselines')
    ap.add_argument('--val', choices=['auto', 'site', 'run'], default='auto', help='auto: a validation SITE if >= 5 sites, else run --val-run of the training sites')
    ap.add_argument('--val-run', type=int, default=5)
    ap.add_argument('--cor-rec', choices=['latlon', 'none', 'latlon+motion', 'motion'],
                    help="receiver input: z-scored [Lat,Lon], nothing, [Lat,Lon,speed,heading] or speed+heading only "
                         "(default: as in the paper, nothing at the static locations and [Lat,Lon,speed,heading] on the routes)")
    ap.add_argument('--mode', choices=['static', 'route'], default='static', help='prep: static sites or kinematic routes')
    ap.add_argument('--route-glob', default='FE_UKC_dynamic,Medvode_Topol_dynamic,T0*', help='prep --mode route: route folder patterns')
    ap.add_argument('--truth-root', help='prep --mode route: where to search <route>.nmea (default: --data-root)')
    ap.add_argument('--truth-json', help='prep --mode route: {"<route>": "<path to truth .nmea>"}')
    ap.add_argument('--leap', type=float, default=18.0, help='prep --mode route: GPS-UTC seconds, used when the truth time base '
                                                             'cannot be estimated from the clean runs')
    ap.add_argument('--route-split', default='1,2,3/4/5', help='routes: train runs / validation runs / test runs')
    ap.add_argument('--folds', help='comma list of held-out sites (default: all)')
    ap.add_argument('--force', action='store_true', help='allow adding jobs to a folder trained with different settings')
    ap.add_argument('--models', help='comma list of model-name prefixes to run, e.g. multi,base2_ (default: all)')
    ap.add_argument('--variants', help='ablation: comma list of variant names/slugs to run (default: all)')
    ap.add_argument('--hist', type=int, default=WIN, help='epochs of history the model reads (default 10)')
    ap.add_argument('--edges', default='star', choices=['star', 'none', 'sat2rec', 'star+mesh', 'mesh'])
    ap.add_argument('--memory', default='persat', choices=['persat', 'cold', 'shared'])
    ap.add_argument('--conv', default='sage', choices=['sage', 'gat'], help='aggregation in the gates: GraphSAGE mean (paper) or GATv2 attention')
    ap.add_argument('--sat-feats', default='snr,az,el', help="satellite features kept, e.g. 'snr,az' (others zeroed)")
    ap.add_argument('--exp', help='transfer: comma list of route (new route + calibration) and jammer (jammer type / power left '
                                  'out); default: all available for the cache')
    ap.add_argument('--ks', default='4,10,19,38,57', help='transfer route: calibration sizes (recordings of the new route)')
    ap.add_argument('--calib-routes', default='FE_UKC_dynamic,T07_Skofja_Loka_Kranj', help='transfer route: routes with calibration curves')
    ap.add_argument('--rail-glob', default='T0*', help='rail-report: route folder patterns of the railway routes')
    a = ap.parse_args()
    if a.cmd in ('prep', 'all'):
        if not a.data_root: sys.exit('--data-root is required for prep')
        prep(a)
    if a.cmd in ('selftest', 'all'): selftest(a)
    if a.cmd in ('run', 'all'): run(a)
    if a.cmd in ('report', 'all'): report(a)
    if a.cmd == 'ablation': ablation(a)
    if a.cmd == 'ablation-report': ablation_report(a)
    if a.cmd == 'indicator': indicator(a)
    if a.cmd == 'transfer': transfer(a)
    if a.cmd == 'transfer-report': transfer_report(a)
    if a.cmd == 'rail-report': rail_report(a)


if __name__ == '__main__':
    main()
