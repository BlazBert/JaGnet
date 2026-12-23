#!/usr/bin/env python3
"""Table III, non-learned reference: a threshold on the GPS C/N0.

A 10-s window (the windows of the models, stride 10) is flagged as jammed when the mean C/N0 of its GPS satellites over the
window lies below a threshold, the 1st percentile of this mean over the unjammed laboratory training windows (all
repetitions except the validation repetition), i.e. 1 % false positives on the laboratory training data. The rows match
jammertest_detect.py (same windows and C/N0-drop bins) and antarctica_summary.py (same events, minutes and test days).

    python3 threshold_detect.py --cache results/final/cache.pkl --jt data/GNSS_DATASET_JAMMING_SPOOFING/Jamming \
        --cruise data/laura_bassi > results/threshold_detect.md
"""
import argparse, csv, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import antarctica_detect as A
import antarctica_summary as S
import jammertest_detect as JT
J = A.J


def window_means(runs):
    """Mean C/N0 of the GPS satellites over every model window (stride 10, J.WIN epochs), in the order of window_runs."""
    out = []
    for r in runs:
        for s in J.wstarts(len(r['itow'])):
            v = r['satf'][int(r['off'][s]):int(r['off'][s + J.WIN]), 0]
            out.append(float(v.mean()) if len(v) else -np.inf)            # no GPS satellite tracked: lowest C/N0
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True); ap.add_argument('--jt'); ap.add_argument('--cruise')
    ap.add_argument('--events', help='cruise event table (default: <cruise>/interference_events.csv)')
    ap.add_argument('--skip-every', type=int, default=10, help='as in antarctica_detect.py: leave out every k-th cruise day')
    ap.add_argument('--n-clean', type=int, default=5000)
    ap.add_argument('--percentile', type=float, default=1.0, help='threshold = this percentile of the unjammed windows')
    ap.add_argument('--tz-offset-h', type=int, default=2); ap.add_argument('--margin', type=float, default=60.0)
    ap.add_argument('--exclude', default='1.11.7')
    a = ap.parse_args()
    A.setup(a.cache, 1)
    runs = J.CACHE['runs']; vr = J.CFG['val_run']
    tr = [r for r in runs if r['run'] != vr]
    m_tr = window_means(tr)
    c_tr = np.array([r['cond'] for r in tr for _ in J.wstarts(len(r['itow']))])
    tau = float(np.percentile(m_tr[c_tr == 'NONE'], a.percentile))
    print('# C/N0-threshold detector: laboratory threshold, tested over the air\n')
    print(f'Training: {a.cache} ({len(tr)} recordings). A 10-s window is flagged when the mean C/N0 of its GPS satellites is below '
          f'{tau:.2f} dB-Hz, the {a.percentile:g}st percentile of the unjammed training windows (n = {int((c_tr == "NONE").sum())}).\n')

    if a.jt:
        exclude = tuple(x for x in a.exclude.split(',') if x)
        jt = JT.scenario_runs(a.jt, a.tz_offset_h, a.margin, exclude)
        wr = A.window_runs(jt)
        last = np.array([s + J.WIN - 1 for r in jt for s in J.wstarts(len(r['itow']))])
        phase = np.array([jt[i]['info']['phase'][e] for i, e in zip(wr, last)])
        scen = np.array([jt[i]['info']['scenario'] for i in wr])
        cno = np.array([np.mean(jt[i]['satf'][jt[i]['off'][e]:jt[i]['off'][e + 1], 0]) if jt[i]['off'][e + 1] > jt[i]['off'][e] else np.nan
                        for i, e in zip(wr, last)])                      # as in jammertest_detect.py (bins of the C/N0 drop)
        drop = np.full(len(wr), np.nan)
        for sname in set(scen):
            b = (scen == sname) & (phase == 'before')
            if b.any(): drop[scen == sname] = np.nanmean(cno[b]) - cno[scen == sname]
        flag = window_means(jt) < tau
        print(f'**Jammertest 2024** ({len(jt)} segments, {len(wr)} windows; C/N0 drop as in jammertest_detect.py)\n')
        print('| windows | n | C/N0 threshold (%) |\n|---|---|---|')
        rows = [('before jamming (false positives)', phase == 'before')]
        rows += [(f'during, C/N0 drop {lab}', (phase == 'during') & (drop >= lo) & (drop < hi))
                 for lo, hi, lab in ((3, 6, '3 to 6 dB'), (6, 10, '6 to 10 dB'), (10, 99, '10 dB or more'))]
        for nm, m in rows:
            if m.any(): print(f'| {nm} | {m.sum()} | {100 * flag[m].mean():.1f} |')
        print()

    if a.cruise:
        cr = A.load_cruise(a.cruise, a.n_clean, 0)
        days = sorted({r['info']['day'] for r in cr}); skip = set(days[::a.skip_every]) if a.skip_every > 0 else set()
        test = [r for r in cr if r['info']['day'] not in skip]
        ev_path = a.events or os.path.join(a.cruise, 'interference_events.csv')
        events = list(csv.DictReader(open(ev_path))) if os.path.exists(ev_path) else []
        base = dict(wkey=np.array([r['info']['wkey'] for r in test]), label=np.array([r['info']['label'] for r in test]),
                    win_run=A.window_runs(test))
        R0 = S.metrics(base, window_means(test) < tau, events)
        print(f'**Laura Bassi cruise**, test days ({len(test)} windows of 60 s, every {a.skip_every}th day left out)\n')
        print('| metric | C/N0 threshold (%) |\n|---|---|')
        for k in S.METRICS:
            k0, n0 = R0[k]; print(f'| {k} (n = {n0}) | {100 * k0 / n0 if n0 else float("nan"):.1f} |')
        print()

if __name__ == '__main__':
    main()
