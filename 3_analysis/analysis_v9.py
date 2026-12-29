# Power of the tests (simulation).   python analysis_v9.py  ->  numbers_v9.json
import io, itertools, json, sys, zipfile, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / '2_results' / f'DG11_run{k}.zip') for k in (2, 3)}; f = float; J = lambda k, t: json.loads(Z[k].read('results/' + t)); A = lambda k, t: np.load(io.BytesIO(Z[k].read('results/' + t)))
R, Q = pd.DataFrame(J(3, 'ds.json')), pd.DataFrame(J(3, 'ds_new.json')); CL = sorted(R['cat'].unique()); code = lambda d: d['cat'].map({c: i for i, c in enumerate(CL)}).to_numpy(); T = R[R.split != 'train'].reset_index(drop=True); g53 = (Q.groupby('loc').id.transform('size') >= 20).to_numpy(); ND = {'new': (code(Q), g53, 'new', Q), 'trans_test': (code(T), (T.split == 'trans_test').to_numpy(), 'pred2', T)}; M4 = 'bsrc'; full = lambda t, m, v: A(3 if m == 'c' else 2, f'{ND[t][2]}_{m}_{v}.npy')
out = {'f1': {}, 'f1_acc': {}}
def F1(p, y, C):   # macro-F1 of one seed, over classes with at least 20 crops in the set
    n = np.bincount(y * 15 + p, minlength=225).reshape(15, 15); tp = np.diag(n); return np.mean([2 * tp[c] / (n[c].sum() + n[:, c].sum()) for c in C])
for t, (y, k, _, d) in ND.items():
    C = [c for c in range(15) if (y[k] == c).sum() >= 20]; out['f1'][t] = {'n_classes': len(C)}
    for m in M4:
        g = {v: np.array([F1(p[k].astype(int), y[k], C) for p in full(t, m, v)]) * 100 for v in ('p15', 'p40', 'p100')}; out['f1'][t][m] = {v: f((g[v] - g['p15']).mean()) for v in ('p40', 'p100')} | {'p15': f(g['p15'].mean())}
# power of the H1 test: shifts the observed 40% differences so that their mean is exactly −1 or −2 points, resamples the 53 locations, and runs the same sign flipping + Holm procedure over five levels
loc = Q['loc'].to_numpy(); y, k, _, _ = ND['new']; WIDTH = ['p20', 'p25', 'p40', 'p60', 'p100']; place = lambda m, v: 100 * pd.Series(((full('new', m, v) == y).mean(0) - (full('new', m, 'p15') == y).mean(0))[k]).groupby(loc[k]).mean().to_numpy(); r = np.random.default_rng(7); S = (r.integers(0, 2, size=(2000, 53)) * 2 - 1).astype(np.float64); out['power'] = {}
for m in 'bsr':
    D = np.stack([place(m, v) for v in WIDTH]); out['power'][m] = {}
    for h in (1, 2):
        X = D.copy(); X[2] += -h - X[2].mean(); n = 0
        for _ in range(1000):
            E = X[:, r.integers(0, 53, 53)].astype(np.float64); p = ((np.abs(E @ S.T) >= np.abs(E.sum(1))[:, None] - 1e-3).sum(1) + 1) / 2001; cell = np.argsort(p); c = np.maximum.accumulate(np.minimum(1, p[cell] * (5 - np.arange(5)))); n += c[list(cell).index(2)] < .05 and E[2].mean() < 0
        out['power'][m][str(h)] = n / 10
# boxes cut by the image edge change their aspect ratio: distortion at 15% against 100%
def ratio(d, p): b = np.array(d.box.tolist()); w, h = d.W.to_numpy(), d.H.to_numpy(); x1, y1, x2, y2 = b[:, 0] - p * b[:, 2], b[:, 1] - p * b[:, 3], b[:, 0] + (1 + p) * b[:, 2], b[:, 1] + (1 + p) * b[:, 3]; q = (np.minimum(w, x2) - np.maximum(0, x1)) / (np.minimum(h, y2) - np.maximum(0, y1)); return q
a, b = ratio(R, .15), ratio(R, 1); out['distorted'] = {'long_over_1.5': {'p15': f(100 * (np.maximum(a, 1 / a) > 1.5).mean()), 'p100': f(100 * (np.maximum(b, 1 / b) > 1.5).mean())}, 'changed_over_15%': f(100 * (np.maximum(a / b, b / a) > 1.15).mean())}
(O / 'numbers_v9.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8'); print(json.dumps(out, ensure_ascii=False, indent=1))
