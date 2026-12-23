#!/usr/bin/env python3
"""Table III, Laura Bassi cruise: summary of the predictions of antarctica_detect.py (--save files). Per model, mean over
seeds: interference events detected with a maximum C/N0 drop above 6 dB and of 3 to 6 dB (an event counts as detected when
any of its minutes is flagged), and clean minutes flagged (false positives; a minute counts as flagged when any of its 10-s
windows is flagged). Keys: '<model>_s<seed>_pred'.

    python3 antarctica_summary.py --events <cruise>/interference_events.csv pred.npz [more.npz ...]
"""
import argparse, csv, re
import numpy as np

KEY = re.compile(r'^(?P<kind>multi|base2_[a-z]+)_s(?P<seed>\d+)_pred$')
NAMES = {'multi': 'JaGNet', 'base2_gcnn': 'GCNN', 'base2_tsmixer': 'TSMixer', 'base2_st': 'Set Transformer',
         'base2_tst': 'Set Transformer + LSTM'}
METRICS = ('clean minutes flagged', 'events, C/N0 drop 3-6 dB', 'events, C/N0 drop > 6 dB')


def metrics(base, flag, events):
    """Window flags of one model and seed -> {metric: (count, n)}."""
    wr, lab = base['win_run'], base['label']
    anyr = np.zeros(len(base['wkey']), bool); np.logical_or.at(anyr, wr, flag)
    wk = dict(zip(base['wkey'].astype(int).tolist(), anyr.tolist()))
    grp = {'events, C/N0 drop > 6 dB': [], 'events, C/N0 drop 3-6 dB': []}
    for e in events:
        hit = [wk[k] for k in range(int(e['t_start_ns']) // 60_000_000_000, int(e['t_end_ns']) // 60_000_000_000 + 1) if k in wk]
        if not hit: continue
        grp['events, C/N0 drop > 6 dB' if float(e['cno_drop_max']) > 6 else 'events, C/N0 drop 3-6 dB'].append(any(hit))
    out = {k: (int(sum(v)), len(v)) for k, v in grp.items()}
    m = lab == 'clean'; out['clean minutes flagged'] = (int(anyr[m].sum()), int(m.sum()))
    return out


def collect_dicts(items):
    """items: [(base dict, {key: predicted class array})] -> bases, preds keyed by (model, seed)."""
    bases, preds = {}, {}
    for base, arrs in items:
        for k, v in arrs.items():
            m = KEY.match(k)
            if m:
                key = (m['kind'], int(m['seed']))
                preds[key] = np.asarray(v) != 'NONE'; bases[key] = base
    return bases, preds


def collect_files(paths):
    items = []
    for p in paths:
        z = np.load(p, allow_pickle=True)
        base = {k: z[k] for k in ('wkey', 'label', 'win_run') if k in z.files}
        items.append((base, {k: z[k] for k in z.files if KEY.match(k)}))
    return collect_dicts(items)


def report(bases, preds, events):
    kinds = sorted({k for k, _ in preds}, key=lambda k: (k != 'multi', k))
    rows, ns = [], {}
    for kind in kinds:
        seeds = sorted(s for k, s in preds if k == kind)
        res = [metrics(bases[(kind, s)], preds[(kind, s)], events) for s in seeds]
        for c in METRICS: ns.setdefault(c, res[0][c][1])
        rows.append((kind, len(seeds), [np.mean([100 * r[c][0] / r[c][1] if r[c][1] else np.nan for r in res]) for c in METRICS]))
    print('**Detection on the cruise test days: % flagged, mean over seeds**\n')
    print('| model | seeds | ' + ' | '.join(f'{c} (n = {ns[c]})' for c in METRICS) + ' |\n|---|---|' + '---|' * len(METRICS))
    for kind, n, v in rows: print(f'| {NAMES.get(kind, kind)} | {n} | ' + ' | '.join(f'{x:.1f}' for x in v) + ' |')
    print()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--events', required=True); ap.add_argument('npz', nargs='+')
    a = ap.parse_args()
    bases, preds = collect_files(a.npz)
    report(bases, preds, list(csv.DictReader(open(a.events))))


if __name__ == '__main__':
    main()
