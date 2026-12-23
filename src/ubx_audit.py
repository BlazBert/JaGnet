"""Audit of the UBX recordings for the dataset section of the paper (Section V-A).

Per recording: logged UBX message types, NAV-PVT solution type (diffSoln, carrSoln), satellites used in the fix and
tracked (C/N0 > 0) per constellation at whole GPS seconds (NAV-SAT svUsed flag), and the timing of the log relative
to the jammer switch-on (meta.json jammer_on_itow_ms). Summary per static/route and jammer setting.

    python3 ubx_audit.py --data <data root> [--out results/ubx_audit]   ->  <out>.md, <out>.csv
"""
import argparse, collections, csv, glob, json, multiprocessing as mp, os, re, struct
from jagnet import iter_ubx

GN = {0: 'GPS', 1: 'SBAS', 2: 'GAL', 3: 'BDS', 5: 'QZSS', 6: 'GLO'}
MSG = {(0x01, 0x07): 'NAV-PVT', (0x01, 0x35): 'NAV-SAT', (0x01, 0x22): 'NAV-CLOCK', (0x02, 0x14): 'RXM-MEASX',
       (0x02, 0x15): 'RXM-RAWX', (0x02, 0x13): 'RXM-SFRBX', (0x02, 0x59): 'RXM-RLM', (0x0A, 0x38): 'MON-RF',
       (0x0A, 0x31): 'MON-SPAN', (0x0D, 0x01): 'TIM-TP'}
SYS = ('GPS', 'GAL', 'BDS', 'GLO', 'QZSS', 'SBAS')


def audit(path):
    meta = {}
    try: meta = json.load(open(os.path.splitext(path)[0] + '.meta.json'))
    except Exception: pass
    on = meta.get('jammer_on_itow_ms'); msgs = collections.Counter(); used = collections.Counter(); trk = collections.Counter()
    t_pvt, n_sat, diff, carr = [], 0, 0, 0
    for c, i, p in iter_ubx(open(path, 'rb').read()):
        msgs[MSG.get((c, i), f'{c:02X}-{i:02X}')] += 1
        if (c, i) == (0x01, 0x07) and len(p) >= 92:
            t_pvt.append(struct.unpack_from('<I', p, 0)[0]); diff += (p[21] >> 1) & 1; carr += ((p[21] >> 6) & 3) > 0
        elif (c, i) == (0x01, 0x35) and len(p) >= 8 and struct.unpack_from('<I', p, 0)[0] % 1000 == 0:
            n_sat += 1
            for k in range(p[5]):
                o = 8 + 12 * k
                if o + 12 > len(p): break
                g = GN.get(p[o], str(p[o]))
                if p[o + 2] > 0: trk[g] += 1
                if struct.unpack_from('<I', p, o + 8)[0] & 0x8: used[g] += 1
    rel = path.split(os.sep)
    m = re.search(r'_(NONE|3CW|CW|FM)_pwr(-?\d+)dBm', os.path.basename(path))
    jam, pw = (m.group(1), int(m.group(2))) if m else (meta.get('jammer_type', '?'), meta.get('jammer_power_dbm', 0))
    t0 = min(t_pvt) if t_pvt else None
    return dict(file=os.path.basename(path), folder=rel[-3] if len(rel) > 2 else '', jam=jam, pw=0 if jam == 'NONE' else pw,
                pvt=len(t_pvt), diffSoln=diff, carrSoln=carr, sat_epochs=n_sat,
                log_start_rel_on_s=None if on is None or t0 is None else (t0 - on) / 1000.0,
                log_span_s=None if t0 is None else (max(t_pvt) - t0) / 1000.0, msgs=dict(msgs),
                **{f'used_{g}': used[g] / max(n_sat, 1) for g in SYS}, **{f'trk_{g}': trk[g] / max(n_sat, 1) for g in SYS})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--data', required=True); ap.add_argument('--out', default='results/ubx_audit')
    ap.add_argument('--workers', type=int, default=os.cpu_count()); a = ap.parse_args()
    files = sorted(f for f in glob.glob(os.path.join(a.data, '**', '*.ubx'), recursive=True) if f'{os.sep}_' not in f)
    with mp.Pool(a.workers) as p: R = p.map(audit, files, chunksize=4)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    keys = [k for k in R[0] if k != 'msgs']
    with open(a.out + '.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow({k: r[k] for k in keys}) for r in R]
    kind = lambda r: 'static' if 'static' in r['folder'].lower() or 'static' in r['file'].lower() else 'route'
    agg = collections.defaultdict(list); [agg[(kind(r), r['jam'], r['pw'])].append(r) for r in R]
    mean = lambda rs, k: sum(r[k] for r in rs) / len(rs)
    msgs = collections.Counter(); [msgs.update(r['msgs'].keys()) for r in R]
    st = [r['log_start_rel_on_s'] for r in R if r['log_start_rel_on_s'] is not None]; sp = [r['log_span_s'] for r in R if r['log_span_s']]
    L = [f'# UBX audit of {len(R)} recordings under {a.data}', '',
         f'- NAV-PVT epochs: {sum(r["pvt"] for r in R)}; with differential solution (diffSoln): {sum(r["diffSoln"] for r in R)}; '
         f'with carrier-phase solution (carrSoln > 0): {sum(r["carrSoln"] for r in R)}',
         f'- Message types (number of recordings containing them): {dict(msgs)}',
         f'- First logged epoch relative to jammer switch-on: {min(st):.1f} to {max(st):.1f} s; log span {min(sp):.1f} to {max(sp):.1f} s', '',
         '| set | jammer | power (dBm) | recordings | used GPS | used GAL | used BDS | used other | tracked GPS | tracked GAL | tracked BDS |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for k in sorted(agg, key=lambda k: (k[0], k[1], -k[2])):
        rs = agg[k]; oth = sum(mean(rs, f'used_{g}') for g in ('GLO', 'QZSS', 'SBAS'))
        L.append(f'| {k[0]} | {k[1]} | {k[2]} | {len(rs)} | ' + ' | '.join(f'{mean(rs, f"used_{g}"):.1f}' for g in ('GPS', 'GAL', 'BDS'))
                 + f' | {oth:.1f} | ' + ' | '.join(f'{mean(rs, f"trk_{g}"):.1f}' for g in ('GPS', 'GAL', 'BDS')) + ' |')
    L += ['', 'used = satellites per 1-s epoch flagged svUsed in UBX-NAV-SAT; tracked = satellites per epoch with C/N0 > 0.']
    open(a.out + '.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))


if __name__ == '__main__':
    main()
