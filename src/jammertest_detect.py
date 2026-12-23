#!/usr/bin/env python3
"""Table III, Jammertest 2024: detection by laboratory-trained models on the jamming recordings of Universite Gustave
Eiffel (u-blox ZED-F9P, over the air, Andoya; dataset GNSS_DATASET_JAMMING_SPOOFING, folder Jamming/).

Models as in antarctica_detect.py (static scenario: GPS satellites [C/N0, azimuth, elevation], no receiver input), trained on
the laboratory recordings of a static cache; --models multi (JaGNet) and/or the two-head baselines base2_<name>, several
seeds, parallel jobs. Each scenario folder holds a .ubx log (NAV-PVT, NAV-SAT at 1 Hz), mon_rf.csv (the receiver's jamming
state) and scenario.json with the jamming period, whose times are local time (CEST, UTC+2, --tz-offset-h). Windows that end
more than --margin s before the start are clean, windows inside the period by more than --margin s are jammed. Scenarios
in --exclude are left out (default 1.11.7, whose degradation outlasts its logged period by more than 10 min).

    python3 jammertest_detect.py --cache <static GPS-only cache.pkl> --jt <...>/Jamming \
        --models multi,base2_gcnn,base2_tsmixer,base2_st,base2_tst --seeds 5 --workers 10 --threads 4 > jammertest_detect.md
"""
import argparse, csv, glob, json, os, sys, time
import multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import antarctica_detect as A
J = A.J
NAMES = A.NAMES


def scenario_runs(folder, tz_h, margin, exclude=()):
    out = []
    for sj in sorted(glob.glob(os.path.join(folder, '*', '*', '*', '*', 'scenario.json'))):
        d = os.path.dirname(sj); meta = json.load(open(sj)); ub = glob.glob(os.path.join(d, '*.ubx'))
        if not ub or meta.get('scenario_id') in exclude: continue
        log = {e['event']: e['timestamp_utc'] for e in meta.get('attack_log', [])}
        tod = lambda s: (int(s[11:13]) - tz_h) * 3600 + int(s[14:16]) * 60 + int(s[17:19])
        start, end = tod(log['Jamming started']), tod(log['Jamming end'])
        pvt, sat = J.parse_ubx(ub[0])
        js = {}
        with open(os.path.join(d, 'mon_rf.csv')) as fh:
            for r in csv.DictReader(fh):
                try: js[int(float(r['matched_iTOW']))] = int(float(r['jammingState_01'] or 0))
                except (ValueError, KeyError): pass
        jk = np.array(sorted(js)) if js else None
        ts = [t for t in sorted(sat) if t in pvt and pvt[t][0] in (3, 4)]
        segs, cur = [], []
        for t in ts:
            if cur and t - cur[-1] > 1500: segs.append(cur); cur = []
            cur.append(t)
        if cur: segs.append(cur)
        state = meta.get('attack_parameters', {}).get('Rover states')
        for seg in segs:
            itow, rec, satf, sid, off, mot, phase, rx = [], [], [], [], [0], [], [], []
            for t in seg:
                g = [x for x in sat[t] if x[0] == 'G' and x[2] > 0 and 1 <= x[1] <= 32]
                _, lat, lon, spd, hd = pvt[t]
                itow.append(t); rec.append((lat, lon)); mot.append((spd, 0.0, 1.0))
                for x in g: satf.append((x[2], x[4], x[3])); sid.append(x[1])
                off.append(len(sid))
                u = (t / 1000.0 - 18) % 86400
                phase.append('before' if u < start - margin else 'during' if start + margin <= u <= end - margin else 'after' if u > end + margin else 'edge')
                rx.append(js[int(jk[np.argmin(np.abs(jk - t))])] >= 2 if jk is not None else False)
            if len(itow) < J.WIN: continue
            out.append(dict(site='jammertest', jam='NONE', pw='0', run=0, cond='NONE',
                            info=dict(scenario=meta.get('scenario_id'), state=state, phase=np.array(phase), rx=np.array(rx)),
                            itow=np.array(itow, np.int64), rec=np.array(rec, np.float64), tgt=np.zeros((len(itow), 2), np.float32),
                            mot=np.array(mot, np.float64), off=np.array(off, np.int64), satf=np.array(satf, np.float32).reshape(-1, 3),
                            sid=np.array(sid, np.int64)))
    return out


_W = {}


def _init_worker(cache, threads, folder, tz_h, margin, exclude):
    import warnings; warnings.filterwarnings('ignore')
    A.setup(cache, threads)
    runs = J.CACHE['runs']; vr = J.CFG['val_run']
    _W.update(tr=[r for r in runs if r['run'] != vr], va=[r for r in runs if r['run'] == vr],
              jt=scenario_runs(folder, tz_h, margin, exclude))


def _job(args):
    kind, seed = args
    t0 = time.time(); model, sc, best, ep = J.train(kind, _W['tr'], _W['va'], J.CLS_FULL, seed, 'none')
    R = J.infer('multi', model, sc, _W['jt'], 'none', J.CLS_FULL)
    return dict(kind=kind, seed=seed, epochs=ep, secs=time.time() - t0, flag=np.array(J.CLS_FULL)[R[:, 2:].argmax(1)] != 'NONE')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True); ap.add_argument('--jt', required=True)
    ap.add_argument('--models', default='multi', help='comma list: multi (JaGNet), base2_gcnn, base2_tsmixer, base2_st, base2_tst')
    ap.add_argument('--seeds', type=int, default=1)
    ap.add_argument('--workers', type=int, default=1); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--tz-offset-h', type=int, default=2); ap.add_argument('--margin', type=float, default=60.0)
    ap.add_argument('--exclude', default='1.11.7', help='comma list of scenario ids to leave out')
    a = ap.parse_args()
    models = [m for m in a.models.split(',') if m]; exclude = tuple(x for x in a.exclude.split(',') if x)
    bad = [m for m in models if m not in NAMES]
    if bad: raise SystemExit(f'unknown --models {bad}; use {list(NAMES)}')
    _init_worker(a.cache, a.threads, a.jt, a.tz_offset_h, a.margin, exclude)
    jt = _W['jt']; wr = A.window_runs(jt)
    last = np.array([s + J.WIN - 1 for r in jt for s in J.wstarts(len(r['itow']))])
    phase = np.array([jt[i]['info']['phase'][e] for i, e in zip(wr, last)])
    rxflag = np.array([jt[i]['info']['rx'][e] for i, e in zip(wr, last)])
    scen = np.array([jt[i]['info']['scenario'] for i in wr])
    cno = np.array([np.mean(jt[i]['satf'][jt[i]['off'][e]:jt[i]['off'][e + 1], 0]) if jt[i]['off'][e + 1] > jt[i]['off'][e] else np.nan for i, e in zip(wr, last)])
    drop = np.full(len(wr), np.nan)
    for sname in set(scen):
        b = (scen == sname) & (phase == 'before')
        if b.any(): drop[scen == sname] = np.nanmean(cno[b]) - cno[scen == sname]
    print('# Identification trained in the laboratory, tested on Jammertest 2024 (u-blox ZED-F9P, over the air)\n')
    print(f'{len(jt)} recording segments, {len(wr)} windows of 10 s with a 3D fix; phases from the attack log (local time = UTC+'
          f'{a.tz_offset_h} h), margin {a.margin:.0f} s; excluded scenarios: {", ".join(exclude) or "none"}.\n')
    jobs = [(k, s) for k in models for s in range(a.seeds)]
    t0 = time.time()
    if a.workers > 1:
        with mp.get_context('spawn').Pool(min(a.workers, len(jobs)), initializer=_init_worker,
                                          initargs=(a.cache, a.threads, a.jt, a.tz_offset_h, a.margin, exclude)) as pool:
            res = pool.map(_job, jobs, chunksize=1)
    else: res = [_job(j) for j in jobs]
    print(f'{len(jobs)} jobs in {time.time() - t0:.0f} s.\n')
    F = {k: [r['flag'] for r in res if r['kind'] == k] for k in models}
    rows = [('before jamming (false positives)', phase == 'before')]
    rows += [(f'during, C/N0 drop {lab}', (phase == 'during') & (drop >= lo) & (drop < hi))
             for lo, hi, lab in ((3, 6, '3 to 6 dB'), (6, 10, '6 to 10 dB'), (10, 99, '10 dB or more'))]
    print('**Share of windows flagged as jammed, mean over seeds (%)**. The C/N0 drop is the fall of the mean GPS C/N0 below the '
          'mean of the windows before jamming of the same scenario. Receiver: UBX-MON-RF jamming state warning or critical.\n')
    print('| windows | n | ' + ' | '.join(NAMES.get(k, k) for k in models) + ' | receiver |\n|---|---|' + '---|' * len(models) + '---|')
    for nm, m in rows:
        if not m.any(): continue
        print(f'| {nm} | {m.sum()} | ' + ' | '.join(f'{100 * np.mean([f[m].mean() for f in F[k]]):.1f}' for k in models)
              + f' | {100 * rxflag[m].mean():.1f} |')

if __name__ == '__main__':
    main()
