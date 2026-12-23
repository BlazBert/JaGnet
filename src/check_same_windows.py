"""Check that two caches contain the same recordings with identical epochs and targets, so that every window, and
therefore every prediction, can be paired between them (e.g. GPS-only paper runs vs. all-constellation runs).

    python3 check_same_windows.py results/routes/cache.pkl results/routes_gec/cache.pkl   (exit code 1 if not identical)
"""
import pickle, sys
import numpy as np

a, b = (pickle.load(open(p, 'rb'))['runs'] for p in sys.argv[1:3])
A = {r['info']['file']: r for r in a}; B = {r['info']['file']: r for r in b}
common = sorted(set(A) & set(B))
same = [k for k in common if np.array_equal(A[k]['itow'], B[k]['itow']) and np.allclose(A[k]['tgt'], B[k]['tgt'])]
print(f'runs: {len(A)} vs {len(B)}, common {len(common)}, identical epochs and targets {len(same)}')
print(f'satellites per epoch: {np.mean([np.diff(r["off"]).mean() for r in a]):.1f} vs {np.mean([np.diff(r["off"]).mean() for r in b]):.1f}; '
      f'satellite features: {a[0]["satf"].shape[1]} vs {b[0]["satf"].shape[1]}')
ok = len(A) == len(B) == len(common) == len(same)
print('OK: windows identical' if ok else 'MISMATCH: the caches cannot be compared window by window')
sys.exit(0 if ok else 1)
