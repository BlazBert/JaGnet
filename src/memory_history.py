#!/usr/bin/env python3
"""Section VI-G: share of the GPS satellites tracked at the end of a window that lost lock within the window (numpy only).

For every window of the ablation (stride 10, target = last epoch, target epoch >= 30 s into the recording) and every GPS
satellite tracked at the target epoch: whether the satellite was not tracked in at least one of the preceding epochs of the
10-epoch window, i.e. whether its frozen memory bridged an outage. Reported per jammer type.

    python3 memory_history.py --cache results/final/cache.pkl > results/memory_history.md
"""
import argparse, pickle
from collections import defaultdict
import numpy as np

JAMS = ('NONE', 'CW', '3CW', 'FM')
H = 10                                                                  # window length (epochs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cache', required=True)
    a = ap.parse_args()
    c = pickle.load(open(a.cache, 'rb')); runs = c['runs']
    print(f"# GPS satellites that lost lock within the window\n\nCache: {a.cache}; {len(runs)} recordings.\n")
    agg = defaultdict(list)
    for r in runs:
        jam = 'NONE' if r['cond'] == 'NONE' else r['cond'].rstrip('-0123456789')
        T = len(r['itow']); sets = [set(r['sid'][r['off'][k]:r['off'][k + 1]].tolist()) for k in range(T)]
        for s in range(0, T - 9, 10):
            if s < 20: continue                                         # common windows of the ablation (30-epoch history)
            last = s + 9; ks = range(last - H + 1, last + 1)
            for sid in sets[last]:
                tracked = sum(sid in sets[k] for k in ks); since = 0
                for k in reversed(ks):
                    if sid not in sets[k]: break
                    since += 1
                agg[jam].append(since < tracked)
    print('| jammer | satellites | lost lock within the window (%) |\n|---|---|---|')
    for j in JAMS:
        if agg[j]: print(f"| {j} | {len(agg[j])} | {100 * np.mean(agg[j]):.1f} |")
    print()


if __name__ == '__main__':
    main()
