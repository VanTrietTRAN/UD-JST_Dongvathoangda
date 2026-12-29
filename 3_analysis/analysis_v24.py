# Additional: padding by animal size, training at one width and testing at another, square window by elongation of the box.   python analysis_v24.py  ->  numbers_v24.json
import io, json, sys, zipfile, numpy as np, pandas as pd; from pathlib import Path; from scipy import stats
O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / '2_results' / f'DG11_run{k}.zip') for k in '23457'}; J = lambda k, t: json.loads(Z[k].read(f'results/{t}.json')); A = lambda k, t: np.load(io.BytesIO(Z[k].read(f'results/{t}'))); box_px_ = lambda k, t: f'results/{t}' in Z[k].namelist()
P9 = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; M4 = 'bsrc'; D, S = J('2', 'ds'), J('5', 'ds_ser'); TE = [r for r in D if r['split'] != 'train']; i9 = np.array([r['split'] == 'trans_test' for r in TE]); L = {'cal': sorted({r['cat'] for r in D}), 'ser': sorted({r['cat'] for r in S if r['split'] == 'train'})}
R = dict(c53=J('2', 'ds_new'), c9=[r for r in TE if r['split'] == 'trans_test'], ser=[r for r in S if r['split'] == 'check']); LEARN = dict(cal=[r for r in D if r['split'] == 'train'], ser=[r for r in S if r['split'] == 'train']); FEW = dict(c53=20, c9=1, ser=20); BENCH = dict(c53='cal', c9='cal', ser='ser')
Y = {t: np.array([L[BENCH[t]].index(r['cat']) for r in q]) for t, q in R.items()}; lo = {t: np.array([str(r['loc']) for r in q]) for t, q in R.items()}; side = lambda q: np.array([(r['box'][2] * r['box'][3]) ** .5 * 1024 / max(r['W'], r['H']) for r in q])
def full(m, v, t):
    if t == 'ser': return A('5', f'e5_{m}_{v}.npy')
    k = '3' if m == 'c' else '2'
    if t == 'c53': return A(k, f'new_{m}_{v}.npy')
    n = f'pred2_{m}_{v}.npy'; return (A(k, n) if box_px_(k, n) else A('4', f'old/pred_{m}_{v}.npy'))[:, i9]
dg = lambda m, v, t: (full(m, v, t).astype(int) == Y[t]).mean(0)
def place(t, d, k=None, few=None): k = np.ones(len(lo[t]), bool) if k is None else k; q = pd.Series(100 * np.asarray(d, float)[k]).groupby(lo[t][k]).agg(['mean', 'size']); return q.loc[q['size'] >= (FEW[t] if few is None else few), 'mean']
def summary(x): n, avg, se = len(x), x.mean(), x.std(ddof=1) / len(x) ** .5; a, b = stats.t.ppf([.975, .95], n - 1); return dict(avg=float(avg), kt95=[float(avg - a * se), float(avg + a * se)], kt90=[float(avg - b * se), float(avg + b * se)], n=int(n))
out = {}
# ---- 1. the four size groups of the paper (box side on 1,024 px images)
MARK = [0, 64, 128, 256, 1e9]; NH = lambda q: np.digitize(side(q), MARK[1:-1]); CH = {}
for bench, results in (('cal', None), ('ser', None)):
    lh = np.array([str(r['loc']) for r in LEARN[bench]]); nh = NH(LEARN[bench]); CH[bench] = {}
    for m in M4:
        z = A('5', f'ser_{m}.npz') if bench == 'ser' else A('3' if m == 'c' else '2', f'inside_{m}.npz'); X = z['inside'].mean(1) if bench == 'ser' else z['other_loc'][:, :, 0, 0].astype(float).mean(1); V = [str(v) for v in z['styles']] if bench == 'ser' else P9; assert X.shape == (9, len(lh))
        def good(k, few): g = pd.DataFrame(X.T[k], columns=V).groupby(lh[k]); w = g.mean()[g.size() >= few]; return w.mean().idxmax()
        CH[bench][m] = dict(common=good(np.ones(len(lh), bool), 20), group=[good(nh == i, 10) for i in range(4)])
out['by_size'] = dict(choose=CH)
for t in R:
    nh = NH(R[t]); T, C, F = {}, {}, {}
    for m in M4: q = CH[BENCH[t]][m]; B = {v: dg(m, v, t) for v in {*q['group'], q['common'], 'p15', 'p100'}}; T[m] = place(t, np.choose(nh, [B[v] for v in q['group']])); C[m] = place(t, B[q['common']]); F[m] = place(t, B['p15']); out['by_size'].setdefault(t, {})[m] = dict(over_common=summary(T[m] - C[m]), over_15=summary(T[m] - F[m]))
    avg = lambda q: sum(q.values()) / 4; out['by_size'][t]['four_net'] = dict(over_common=summary(avg(T) - avg(C)), over_15=summary(avg(T) - avg(F)), common_over_15=summary(avg(C) - avg(F)))
# ---- 2. train at a, test at b
TV = P9 + ['m10']; out['width_diff'] = {}
for m in 'bsr': c = A('4', f'cross_{m}.npz')['right'][:, :, i9] / 10; f = lambda a, b: place('c9', c[P9.index(a), TV.index(b)]); out['width_diff'][m] = {f'train {a}, test {b}': summary(f(a, b) - f('p15', 'p15')) for a, b in [('p15', v) for v in P9 if v != 'p15'] + [('p100', 'p15'), ('p100', 'p100'), ('p40', 'p15')]}; out['width_diff'][m]['at 100%: trained at 15% minus trained at 100%'] = summary(f('p15', 'p100') - f('p100', 'p100'))
# ---- 3. square window: elongated boxes (long side at least 1.5 times the short side) and nearly square boxes
out['square'] = {}
for t, head in (('c53', 'm'), ('ser', 'e')):
    w, h = np.array([r['box'][2:] for r in R[t]], float).T; tl = np.maximum(w, h) / np.minimum(w, h); out['square'][t] = dict(ratio_median=float(np.median(tl)), det_share=float(100 * (tl >= 1.5).mean()), crop_area=float(np.median(tl)))
    for m in M4: Q = {v: (A('7', f'{head}7_{m}_{v}.npy').astype(int) == Y[t]).mean(0) for v in ('q15', 'q100')}; d = Q['q100'] - Q['q15'] - dg(m, 'p100', t) + dg(m, 'p15', t); a, b = place(t, d, tl >= 1.5, 10), place(t, d, tl < 1.5, 10); c = a.index.intersection(b.index); out['square'][t][m] = dict(det=summary(a), near_square=summary(b), diff=summary(a[c] - b[c]))
(O / 'numbers_v24.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['avg'], *q['kt95'])
print('1. padding by animal size; selected on held-out training locations:', CH); [print('  ', t, {m: {k: s(q) for k, q in z.items()} for m, z in out['by_size'][t].items() if m == 'four_net'}, '| per network, gain over one common width:', {m: s(out['by_size'][t][m]['over_common']) for m in M4}) for t in R]
print('2. training and test widths differ, 9 locations, relative to training and testing at 15%'); [print('  ', m, {k: s(q) for k, q in z.items()}) for m, z in out['width_diff'].items()]
print('3. extra loss of the square window relative to the box-shaped window'); [print('  ', t, 'median side ratio %.2f, elongated boxes %.0f%%' % (q['ratio_median'], q['det_share']), {m: {k: s(v) for k, v in q[m].items()} for m in M4}) for t, q in out['square'].items()]
