# Additional: shortfall from the best width at every level, 518 px images at 15% padding, training with random width and testing at 100%, blurred border, animal side with square crops, choosing the width by animal size.   python analysis_v21.py  ->  numbers_v21.json
import json, sys, numpy as np, pandas as pd; from pathlib import Path
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'analysis_v16.py'), '__name__': 'v16'}; exec(compile((O / 'analysis_v16.py').read_text(encoding='utf-8').split('# ---- no padding versus 15%')[0], 'v16', 'exec'), g); A, y, i9, X, keep, place, summary, ch, full, DS, RS, LS, lo, FEW = [g[k] for k in ('A', 'y', 'i9', 'X', 'keep', 'place', 'summary', 'ch', 'full', 'DS', 'RS', 'LS', 'lo', 'FEW')]
import io, zipfile; Z9 = zipfile.ZipFile(O.parent / '2_results' / 'DG11_run9.zip'); T3 = ('c9', 'c53', 'ser'); P9 = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; dg = lambda p, t: (p.astype(int) == y[t]).mean(0); out = {}
# ---- 1. shortfall from the best width of every network (best level read from the test set itself), combined in two ways: three groups of locations with equal weight, or two image sets with equal weight (53 and 44 locations)
AC = {t: {m: {v: float(place(t, dg(full(m, v, t), t)).mean()) for v in P9} for m in 'bsrc'} for t in T3}; R = {v: {t: float(np.mean([max(AC[t][m].values()) - AC[t][m][v] for m in 'bsrc'])) for t in T3} for v in P9}
out['shortfall'] = {v: dict(r, three_group=float(np.mean([r[t] for t in T3])), two_sets=(r['c53'] + r['ser']) / 2) for v, r in R.items()}
# ---- 2. gain of 518 px input at 15% padding, and the gain specific to 100% padding (difference of the two gains)
def new9(m, t): a = np.load(io.BytesIO(Z9.read(f"results/{dict(c9='p', c53='m', ser='e')[t]}9_{m}_h100.npy"))); return a if t != 'c9' or a.shape[1] == len(X['c9']) else a[:, i9]
out['518'] = {}
for t in T3:
    H = {}
    for m, b in (('x', 'b'), ('y', 's')):
        l15 = dg(full(m, 'p15', t), t) - dg(full(b, 'p15', t), t); l100 = dg(full(m, 'p100', t), t) - dg(full(b, 'p100', t), t); h100 = dg(new9(m, t), t) - dg(full(b, 'p100', t), t); H[b] = dict(err_15=l15, err_100=l100, separate=l100 - l15, magnify_separately=h100 - l15)
    out['518'][t] = {b: {k: summary(place(t, d)) for k, d in q.items()} for b, q in H.items()}
# ---- 3. network trained with random α (0 to 1, changing in every pass), tested at 100% against 15%: how much loss is left when animals of all sizes were seen in training
KEY, BENCH = g['KEY'], g['BENCH']; ng = lambda m, v, t: np.stack([A(7, f'ng_{m.lower()}_{BENCH(t)}_{s}.npz')[f'label_{KEY[t]}_{v}'] for s in range(3)])
out['random'] = {t: {m: dict(loss=summary(place(t, dg(ng(m, 'p100', t), t) - dg(ng(m, 'p15', t), t))), fixed_loss=summary(place(t, ch(m, 'p100', 'p15', t))), light_over=summary(place(t, dg(ng(m, 'p100', t), t) - dg(ng(m, 'p15', t), t) - ch(m, 'p100', 'p15', t)))) for m in 'SR'} for t in T3}
# ---- 4. smaller animal, measured with the gray border and with the blurred border: both minus the 15% level at reduced detail (d100)
def d100(m, t): return A(5, f'e5_{m}_d100.npy') if t == 'ser' else A(3 if m == 'c' else 2, f'new_{m}_d100.npy') if t == 'c53' else A(3 if m == 'c' else 2, f'pred2_{m}_d100.npy')[:, i9]
def k100(m, t): return A(5, f'e5_{m}_k100.npy') if t == 'ser' else A(3 if m == 'c' else 2, f'new_{m}_k100.npy') if t == 'c53' else A(3 if m == 'c' else 2, f'pred2_{m}_k100.npy')[:, i9]
m100 = lambda m, t: g['table5'](7, m, 'm100', t)
out['smaller'] = {t: {m: dict(gray=summary(place(t, dg(k100(m, t), t) - dg(d100(m, t), t))), blur=summary(place(t, dg(m100(m, t), t) - dg(d100(m, t), t)))) for m in 'bsrc'} for t in T3}
# ---- 5. animal side in the input image (square root of the box area, 224 px), box-shaped and square crops; median over the counted locations
def side(r, a, square):
    x0, y0, w, h = r['box']; W, H = r['W'], r['H']
    if square: s = min((1 + 2 * a) * max(w, h), W, H); return 224 * (w * h) ** .5 / s
    cw = min(W, x0 + (1 + a) * w) - max(0, x0 - a * w); chh = min(H, y0 + (1 + a) * h) - max(0, y0 - a * h); return 224 * (w * h / (cw * chh)) ** .5
out['side'] = {t: {f"{'q' if q else 'p'}{int(100 * a)}": float(np.median([side(r, a, q) for r, k in zip(X[t], keep[t]) if k])) for q in (0, 1) for a in (.15, 1.)} for t in T3}
# ---- 6. choosing the width for four animal size groups on held-out training locations; against the 15% level and against one common width
BOX_PX = (64, 128, 256); cd = lambda R_: np.digitize([(r['box'][2] * r['box'][3]) ** .5 * 1024 / max(r['W'], r['H']) for r in R_], BOX_PX); TRC = [r for r in DS if r['split'] == 'train']; TRS = [r for r in RS if r['split'] == 'train']; out['by_size'] = {}
def right_learn(m, bench):
    if bench == 'ser': return A(5, f'ser_{m}.npz')['inside'].mean(1)
    z = A(3 if m == 'c' else 2, f'inside_{m}.npz')['other_loc']; return z[:, :, 0, 0].mean(1)   # configuration used in the paper; the selected width matches analysis_v7.py
def new_place(d, R_, k): return pd.Series(d[k]).groupby(np.array([str(r['loc']) for r in R_])[k]).mean().mean()   # one vote per training location
for t, TR_, bench in (('c9', TRC, 'cal'), ('c53', TRC, 'cal'), ('ser', TRS, 'ser')):
    nh, nk = cd(TR_), cd(X[t]); Q = {}
    for m in 'bsrc':
        D = right_learn(m, bench); assert D.shape == (9, len(TR_)); common = P9[int(np.argmax([new_place(d, TR_, np.ones(len(nh), bool)) for d in D]))]; separate = [P9[int(np.argmax([new_place(d, TR_, nh == c) for d in D]))] for c in range(4)]; DT = {v: dg(full(m, v, t), t) for v in {'p15', common, *separate}}; th = np.choose(nk, [DT[v] for v in separate])
        Q[m] = dict(common=common, separate=separate, common_15=DT[common] - DT['p15'], size_15=th - DT['p15'], has_common=th - DT[common])
    out['by_size'][t] = {m: {k: (v if isinstance(v, (str, list)) else summary(place(t, v))) for k, v in q.items()} for m, q in Q.items()}; out['by_size'][t]['avg'] = {k: summary(place(t, sum(q[k] for q in Q.values()) / 4)) for k in ('common_15', 'size_15', 'has_common')}
(O / 'numbers_v21.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['avg'], *q['kt95'])
print('1. shortfall from the best level'); [print('  ', v, {k: '%.2f' % x for k, x in r.items()}) for v, r in out['shortfall'].items()]
print('2. 518 px'); [print('  ', t, b, {k: s(z) for k, z in q.items()}) for t, w in out['518'].items() for b, q in w.items()]
print('3. trained with random α'); [print('  ', t, m, {k: s(z) for k, z in q.items()}) for t, w in out['random'].items() for m, q in w.items()]
print('4. smaller animal, gray border and blurred border'); [print('  ', t, m, {k: s(z) for k, z in q.items()}) for t, w in out['smaller'].items() for m, q in w.items()]
print('5. animal side (px)', {t: {k: round(z) for k, z in q.items()} for t, q in out['side'].items()})
print('6. choice by size'); [print('  ', t, m, {k: (z if isinstance(z, (str, list)) else s(z)) for k, z in q.items()}) for t, w in out['by_size'].items() for m, q in w.items()]
