#!/usr/bin/env python3
"""Section VI-G: C/N0 degradation of the GPS satellites by jammer type and power (numpy only).

All static recordings of a location share one simulated epoch, so a satellite has the same geometry at the same GPS time of
week in every recording. The reference is its mean C/N0 at that time over the unjammed recordings. The degradation of a
jammed recording is reference minus C/N0, and a satellite tracked in the reference but missing in the jammed epoch is lost.
Reported per jammer type and power: mean degradation of the tracked GPS satellites (dB), share of the GPS satellites lost (%),
and spread of the degradation across the GPS satellites of one epoch (SD, dB, epochs with at least 3 tracked).

    python3 detection_physics.py --cache results/final/cache.pkl > results/detection_physics.md
"""
import argparse, pickle
from collections import defaultdict
import numpy as np

JAMS, PWRS = ['CW', '3CW', 'FM'], ['-45', '-50', '-55', '-60', '-65', '-70']
GPS = range(1, 33)                                         # satellite ids of the GPS satellites (PRN 1..32)


def epochs(r):
    """{itow: {sid: cno}} of a run."""
    out = {}
    for k, t in enumerate(r['itow']):
        a, b = int(r['off'][k]), int(r['off'][k + 1])
        out[int(t)] = {int(s): float(c) for s, c in zip(r['sid'][a:b], r['satf'][a:b, 0])}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--cache', required=True); ap.add_argument('--min-ref', type=int, default=3)
    a = ap.parse_args()
    c = pickle.load(open(a.cache, 'rb')); runs = c['runs']
    sites = sorted({r['site'] for r in runs})
    agg = defaultdict(lambda: defaultdict(list))          # cond -> metric -> values
    nref = {}
    for s in sites:
        clean = [epochs(r) for r in runs if r['site'] == s and r['cond'] == 'NONE']
        acc = defaultdict(list)
        for E in clean:
            for t, d in E.items():
                for sid, cno in d.items(): acc[(t, sid)].append(cno)
        ref = defaultdict(dict)                                       # itow -> sid -> reference C/N0
        for (t, sid), v in acc.items():
            if len(v) >= min(a.min_ref, len(clean)): ref[t][sid] = float(np.mean(v))
        nref[s] = (len(clean), len(ref))
        for r in runs:
            if r['site'] != s or r['cond'] == 'NONE': continue
            E = epochs(r); cond = r['cond']
            for t, d in E.items():
                if t not in ref: continue
                gpsdrop = []
                for sid, rc in ref[t].items():
                    if sid not in GPS: continue
                    if sid in d:
                        dr = rc - d[sid]; agg[cond]['drop'].append(dr); agg[cond]['lost'].append(0.0); gpsdrop.append(dr)
                    else: agg[cond]['lost'].append(1.0)
                if len(gpsdrop) >= 3: agg[cond]['spread'].append(float(np.std(gpsdrop)))
    print('# C/N0 degradation of the GPS satellites by jammer type and power\n')
    print(f"Cache: {a.cache}; locations: " + ', '.join(f'{s} ({n} unjammed recordings, {e} reference epochs)' for s, (n, e) in nref.items()) + '\n')
    print('Degradation = mean C/N0 of the satellite at the same GPS time in the unjammed recordings minus its C/N0 under jamming (dB-Hz). '
          'Lost = tracked in the reference, not tracked under jamming. Spread = SD of the degradation across the satellites of one epoch.\n')
    print('| setting | degradation (dB) | lost (%) | spread across satellites (dB) |\n|---|---|---|---|')
    f = lambda v: f'{np.mean(v):.1f}' if len(v) else '–'
    for j in JAMS:
        for p in PWRS:
            G = agg[j + p]
            if G['lost']: print(f"| {j} {p} dBm | {f(G['drop'])} | {100 * np.mean(G['lost']):.1f} | {f(G['spread'])} |")

if __name__ == '__main__':
    main()
