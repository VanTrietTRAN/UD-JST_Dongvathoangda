# Additional: no padding for eight networks, macro-F1 with confidence intervals, the random α network pooled over four widths, and a comparison after matching the two image sets.   python analysis_v16.py  ->  numbers_v16.json
import collections, io, json, sys, zipfile, numpy as np, pandas as pd
from pathlib import Path; from scipy import stats
O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / '2_results' / f'DG11_run{k}.zip') for k in (2, 3, 5, 6, 7)}; J = lambda k, t: json.loads(Z[k].read(f'results/{t}')); A = lambda k, t: np.load(io.BytesIO(Z[k].read(f'results/{t}'))); out = {}
DS = J(5, 'ds.json'); TE = [r for r in DS if r['split'] != 'train']; i9 = np.array([r['split'] == 'trans_test' for r in TE]); RS = J(5, 'ds_ser.json'); CL = np.array(sorted({r['cat'] for r in DS})); LS = np.array(sorted({r['cat'] for r in RS if r['split'] == 'train'}))
X = dict(c9=[r for r in TE if r['split'] == 'trans_test'], c53=J(5, 'ds_new.json'), ser=[r for r in RS if r['split'] == 'check']); assert X['c53'] == J(7, 'ds_new.json'); L = dict(c9=CL, c53=CL, ser=LS); FEW = dict(c9=1, c53=20, ser=20); KEY = dict(c9='gtt', c53='new', ser='ser'); T3 = ('c9', 'c53', 'ser'); BENCH = lambda t: 'ser' if t == 'ser' else 'cal'
y = {t: np.searchsorted(L[t], [r['cat'] for r in X[t]]) for t in T3}; lo = {t: np.array([str(r['loc']) for r in X[t]]) for t in T3}; keep = {t: pd.Series(lo[t]).groupby(lo[t]).transform('size').to_numpy() >= FEW[t] for t in T3}
def table5(k, m, v, t): a = A(k, f'{dict(c9="p", c53="m", ser="e")[t]}{str(k)[0]}_{m}_{v}.npy'); return a[:, i9] if t == 'c9' and a.shape[1] == len(TE) else a
def full(m, v, t):   # predictions (seed, crop), class indices. m lower case: frozen; S, R, C: fine-tuned; x, y: 518 px images
    if m in 'SRC': return np.stack([A(6, f'ft_{m.lower()}_{BENCH(t)}_{v}_{s}.npz')[f'label_{KEY[t]}'] for s in range(3)]).astype(int)
    if m == 'v' or t == 'ser' and m in 'lxy': return table5(6, m, v, t).astype(int)
    if m in 'lxy' or t == 'ser': return table5(5, m, v, t).astype(int)
    if t == 'c53': return A(3 if m == 'c' else 2, f'new_{m}_{v}.npy').astype(int)
    return A(3 if m == 'c' else 2, f'pred2_{m}_{v}.npy')[:, i9].astype(int)
def place(t, d, mask=None, few=None): k = keep[t] if mask is None else mask; s = pd.Series(100 * np.asarray(d, float)[k]).groupby(lo[t][k]); return s.mean()[s.size() >= (few or FEW[t])]
def summary(D): D = np.asarray(D, float); n = len(D); avg, se = D.mean(), D.std(ddof=1) / n ** .5; a, b = stats.t.ppf([.975, .95], n - 1); return dict(avg=float(avg), kt95=[float(avg - a * se), float(avg + a * se)], kt90=[float(avg - b * se), float(avg + b * se)], n=n)
ch = lambda m, a, b, t: (full(m, a, t) == y[t]).mean(0) - (full(m, b, t) == y[t]).mean(0); P4 = ('p0', 'p15', 'p40', 'p100')

# ---- no padding versus 15%, eight networks (LoRA was not run at level 0); the 60% level at the 53 locations
out['unpadded'] = {t: {m: summary(place(t, ch(m, 'p0', 'p15', t))) for m in 'sbvrlcSR'} for t in T3}; out['p60'] = {m: summary(place('c53', ch(m, 'p60', 'p15', 'c53'))) for m in 'bsrc'}
# ---- Table 4: one network trained with random α, mean probability over four widths at test time; against the 15% level and against pooling four networks
def pool4(m, t, ng): return np.stack([sum((A(7, f'ng_{m.lower()}_{BENCH(t)}_{s}.npz')[f'{KEY[t]}_{v}'] if ng else A(6, f'ft_{m.lower()}_{BENCH(t)}_{v}_{s}.npz')[KEY[t]]).astype(np.float32) for v in P4).argmax(1) for s in range(3)])
out['nn_pool'] = {}
for t in T3:
    Q = {m: dict(nn=place(t, (pool4(m, t, 1) == y[t]).mean(0)), four=place(t, (pool4(m, t, 0) == y[t]).mean(0)), box_px=place(t, (full(m, 'p15', t) == y[t]).mean(0))) for m in 'SR'}; avg2 = lambda k: (Q['S'][k] + Q['R'][k]) / 2; out['nn_pool'][t] = dict(over_15=summary(avg2('nn') - avg2('box_px')), over_four=summary(avg2('nn') - avg2('four')), four_over_15=summary(avg2('four') - avg2('box_px')))
# ---- macro-F1: change from 15% to 100%; 95% interval from 2,000 resamples of camera locations. rare: species with fewer than 200 training crops
def f1_place(t, m, g):
    k = keep[t]; l = pd.factorize(lo[t][k])[0]; n = l.max() + 1; yy = y[t][k]; K = len(L[t]); learn = collections.Counter(np.searchsorted(L[t], [r['cat'] for r in (RS if t == 'ser' else DS) if r['split'] == 'train']).tolist()); ct = np.bincount(yy, minlength=K); C = ct >= 20; H = C & np.array([learn[c] < 200 for c in range(K)]); W = np.vstack([np.ones(n), *[np.bincount(g.integers(0, n, n), minlength=n) for _ in range(2000)]]); N = np.zeros((n, K)); np.add.at(N, (l, yy), 1); F = {}
    for v in ('p15', 'p100'):
        cell = 0
        P_ = full(m, v, t)
        for p in P_[:, k]: tp, pr = np.zeros((n, K)), np.zeros((n, K)); np.add.at(pr, (l, p), 1); np.add.at(tp, (l, yy), p == yy); cell = cell + 200 * (W @ tp) / np.maximum(1, W @ pr + W @ N)
        F[v] = cell / len(P_)
    d = F['p100'] - F['p15']; box_px = W @ N > 0; q = lambda M: np.where(box_px & M, d, 0).sum(1) / np.maximum(1, (box_px & M).sum(1)); r = lambda M: (lambda z: dict(avg=float(z[0]), kt95=[float(i) for i in np.percentile(z[1:], [2.5, 97.5])]))(q(M)); return dict(f1_15=float(F['p15'][0][C].mean()), changed=r(C), cls=int(C.sum()), **(dict(rare=r(H), n_rare=int(H.sum())) if H.any() else {}))
out['f1'] = {t: {m: f1_place(t, m, np.random.default_rng(1)) for m in 'sbvrlcSRC'} for t in ('c53', 'ser')}
# ---- why the two sets differ: image edges, animal size, night; then match the two sets in number of animals, animal size, day or night and image edges
def describe(t):
    R = X[t]; b = np.array([r['box'] for r in R], float); W, H = [np.array([r[k] for r in R], float) for k in 'WH']; hour = np.array([int(r['date'][11:13]) for r in R]); im = collections.defaultdict(list); [im[r['img']].append(i) for i, r in enumerate(R)]; cx, cy = b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2; others = np.zeros(len(R), bool)
    for z in im.values():
        for i in z: others[i] = any(j != i and abs(cx[j] - cx[i]) <= 1.5 * b[i, 2] and abs(cy[j] - cy[i]) <= 1.5 * b[i, 3] for j in z)
    x0, y0, x1, y1 = np.maximum(0, b[:, 0] - b[:, 2]), np.maximum(0, b[:, 1] - b[:, 3]), np.minimum(W, b[:, 0] + 2 * b[:, 2]), np.minimum(H, b[:, 1] + 2 * b[:, 3])
    return pd.DataFrame(dict(loc=lo[t], others=others, night=(hour < 6) | (hour >= 19), mix=(b[:, 0] >= b[:, 2]) & (b[:, 0] + 2 * b[:, 2] <= W) & (b[:, 1] >= b[:, 3]) & (b[:, 1] + 2 * b[:, 3] <= H), box_px=np.digitize(np.sqrt(b[:, 2] * b[:, 3]) * 1024 / np.maximum(W, H), [64, 128, 256]), remaining=(x1 - x0) * (y1 - y0) / (9 * b[:, 2] * b[:, 3]), ratio=100 * b[:, 2] * b[:, 3] / (W * H), **{m: 100 * ch(m, 'p100', 'p15', t) for m in 'bsrc'}))
M_ = {t: describe(t) for t in ('c53', 'ser')}; out['describe'] = {t: dict(cut_off=100 * float((~M.mix[keep[t]]).mean()), remaining=100 * float(M.remaining[keep[t]].mean()), ratio=float(M.ratio[keep[t]].median()), night=100 * float(M.night[keep[t]].mean()), uncropped={m: summary(place(t, M[m] / 100, M.mix.to_numpy())) for m in 'bsrc'}) for t, M in M_.items()}
g = np.random.default_rng(3); C, S = [M_[t][keep[t] & ~M_[t].others.to_numpy()] for t in ('c53', 'ser')]; col = ['box_px', 'night', 'mix']; bsrc = list('bsrc')
def total(D): D = D.assign(cell=D.box_px * 4 + D.night * 2 + D.mix); l, _ = pd.factorize(D['loc']); n = l.max() + 1; T_, N_ = np.zeros((n, 16, 4)), np.zeros((n, 16)); np.add.at(T_, (l, D.cell.to_numpy(int)), D[bsrc].to_numpy()); np.add.at(N_, (l, D.cell.to_numpy(int)), 1); return T_, N_
(TC, NC), (TS, NS) = total(C), total(S)
def shift(a, b): nc, ns = a @ NC, b @ NS; k = (nc >= 30) & (ns >= 30); w = (nc + ns)[k] / (nc + ns)[k].sum(); f = lambda T_, N_, z: np.einsum('l,lok->ok', z, T_)[k] / N_[k][:, None]; return w @ (f(TS, ns, b) - f(TC, nc, a))
d0 = shift(np.ones(len(NC)), np.ones(len(NS))); B = np.array([shift(np.bincount(g.integers(0, len(NC), len(NC)), minlength=len(NC)).astype(float), np.bincount(g.integers(0, len(NS), len(NS)), minlength=len(NS)).astype(float)) for _ in range(2000)]); out['balance_table'] = {m: dict(avg=float(d0[i]), kt95=[float(z) for z in np.percentile(B[:, i], [2.5, 97.5])]) for i, m in enumerate('bsrc')}

(O / 'numbers_v16.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['avg'], *q['kt95'])
    for t in T3: print('no padding − 15%', t, {m: s(q) for m, q in out['unpadded'][t].items()}); print('   random α pooled over four widths', {k: s(q) for k, q in out['nn_pool'][t].items()})
    print('60% − 15%, 53 locations', {m: s(q) for m, q in out['p60'].items()})
    for t in out['f1']: print('macro-F1', t, {m: ('%.1f' % q['f1_15'], s(q['changed']), s(q['rare']) if 'rare' in q else '') for m, q in out['f1'][t].items()})
    print({t: {k: round(v, 1) for k, v in q.items() if k != 'uncropped'} | {m: s(z) for m, z in q['uncropped'].items()} for t, q in out['describe'].items()}); print('matching the two sets', {m: s(q) for m, q in out['balance_table'].items()})
