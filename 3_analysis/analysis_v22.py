# Additional: 100% against 15% padding with 518 px images, every network in the range 10 to 25%, without birds and rodents, a larger network against voting, real background by day and night.   python analysis_v22.py  ->  numbers_v22.json
import json, sys, numpy as np, pandas as pd; from pathlib import Path
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'analysis_v16.py'), '__name__': 'v16'}; exec(compile((O / 'analysis_v16.py').read_text(encoding='utf-8').split('# ---- no padding versus 15%')[0], 'v16', 'exec'), g); A, y, i9, X, summary, full, DS, lo = [g[k] for k in ('A', 'y', 'i9', 'X', 'summary', 'full', 'DS', 'lo')]; T2 = ('c53', 'ser'); out = {}
dg = lambda m, v, t: (full(m, v, t) == y[t]).mean(0)
def place(t, d, k=None, few=20): k = np.ones(len(lo[t]), bool) if k is None else k; q = pd.Series(100 * np.asarray(d, float)[k]).groupby(lo[t][k]); return q.mean()[q.size() >= few]
# ---- 1. 100% against 15% padding with 518 px input, real detail
out['518'] = {t: {b: summary(place(t, dg(x, 'p100', t) - dg(x, 'p15', t))) for x, b in (('x', 'b'), ('y', 's'))} for t in T2}
# ---- 2. per network: all pairs among 10, 15, 20, 25%. equivalent: networks whose six pairs all lie within the margin of one point (90% interval); width: largest gap between two means
V4 = ('p10', 'p15', 'p20', 'p25'); out['four_level'] = {}
for t in T2:
    for m in 'bsrc': S = {v: place(t, dg(m, v, t)) for v in V4}; C = {f'{b}-{a}': summary(S[b] - S[a]) for i, a in enumerate(V4) for b in V4[i + 1:]}; avg = [s.mean() for s in S.values()]; out['four_level'].setdefault(t, {})[m] = dict(width=float(max(avg) - min(avg)), equivalent=all(-1 < q['kt90'][0] and q['kt90'][1] < 1 for q in C.values()), p25_10=C['p25-p10'])
# ---- 3. without birds and rodents (codes 11 and 99) at the 53 locations: only locations that keep at least 20 crops, compared on those same locations
c = np.array([r['cat'] for r in X['c53']]); rest = ~np.isin(c, (11, 99)); learn = np.array([r['cat'] for r in DS if r['split'] == 'train']); n53 = pd.Series(lo['c53']).groupby(lo['c53']).transform('size').to_numpy() >= 20; out['birds_rodents_confused'] = dict(learn_share=float(100 * np.isin(learn, (11, 99)).mean()), check_share=float(100 * (~rest[n53]).mean()), cars=int((c == 33).sum()), net={})
for m in 'bsrvlcSR': D = dg(m, 'p100', 'c53') - dg(m, 'p15', 'c53'); b = place('c53', D, rest); a = place('c53', D); a = a[a.index.isin(b.index)]; out['birds_rodents_confused']['net'][m] = dict(full_species=summary(a), bench=summary(b))
# ---- 4. one inference pass of a larger network against nine passes: ViT-L at 15% against ViT-B voting over nine widths
P9 = ('p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100')
def vote(m, t): B = np.stack([full(m, v, t) for v in P9]); K = B.max() + 1; cell = (B[..., None] == np.arange(K)).sum(0).astype(float); s = B[3]; np.put_along_axis(cell, s[..., None], np.take_along_axis(cell, s[..., None], -1) + .5, -1); return (cell.argmax(-1) == y[t]).mean(0)   # ties follow the 15% level
out['large_net'] = {t: dict(vitl_over_vitb=summary(place(t, dg('v', 'p15', t) - dg('b', 'p15', t))), vote_over_vitb=summary(place(t, vote('b', t) - dg('b', 'p15', t))), vitl_over_vote=summary(place(t, dg('v', 'p15', t) - vote('b', t)))) for t in T2}
# ---- 5. the real background step (100% window with real background minus gray) by day and night (night: 18:00 to before 06:00), to see whether infrared night images explain the difference between the two sets
k100 = lambda m, t: A(5, f'e5_{m}_k100.npy') if t == 'ser' else A(3 if m == 'c' else 2, f'new_{m}_k100.npy'); out['background_day_night'] = {}
for t in T2:
    hour = np.array([int(r['date'][11:13]) for r in X[t]]); night = (hour < 6) | (hour >= 18); out['background_day_night'][t] = dict(count_share=float(100 * night.mean()), **{n: {m: summary(place(t, dg(m, 'p100', t) - (k100(m, t).astype(int) == y[t]).mean(0), k, 10)) for m in 'bsrc'} for n, k in (('day', ~night), ('night', night))})
(O / 'numbers_v22.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f ± %.2f' % (q['avg'], (q['kt95'][1] - q['kt95'][0]) / 2)
print('1. 100% − 15% padding with 518 px images', {t: {m: s(q) for m, q in z.items()} for t, z in out['518'].items()})
print('2. four levels 10–25%'); [print('  ', t, m, 'largest gap %.2f' % q['width'], '| all six pairs within the margin of one point:', q['equivalent'], '| 25% minus 10%:', s(q['p25_10']), '90%% [%.2f; %.2f]' % tuple(q['p25_10']['kt90'])) for t, z in out['four_level'].items() for m, q in z.items()]
q = out['birds_rodents_confused']; print('3. birds and rodents: %.1f%% of the training images, %.1f%% of the test images; crops of vehicles in the test set: %d' % (q['learn_share'], q['check_share'], q['cars'])); [print('  ', m, 'all species', s(z['full_species']), '| without the two groups', s(z['bench']), z['bench']['n'], 'locations') for m, z in q['net'].items()]
print('4. larger network'); [print('  ', t, {k: s(z) for k, z in q.items()}) for t, q in out['large_net'].items()]
print('5. real background step'); [print('  ', t, 'night %.0f%%' % q['count_share'], {n: {m: s(z) + f" (n={z['n']})" for m, z in q[n].items()} for n in ('day', 'night')}) for t, q in out['background_day_night'].items()]
