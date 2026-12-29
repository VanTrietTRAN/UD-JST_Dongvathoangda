# Additional: pixels on the animal against the amount of background, the gap between the two image sets including the training-location error, the shortfall from the best width.   python analysis_v18.py  ->  numbers_v18.json
import json, sys, numpy as np; from pathlib import Path; from scipy import stats
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'analysis_v16.py'), '__name__': 'v16'}; exec(compile((O / 'analysis_v16.py').read_text(encoding='utf-8').split('# ---- no padding versus 15%')[0], 'v16', 'exec'), g); A, y, i9, X, keep, place, summary, ch, full = [g[k] for k in ('A', 'y', 'i9', 'X', 'keep', 'place', 'summary', 'ch', 'full')]
J = lambda t: json.loads((O / t).read_text(encoding='utf-8')); N, U = J('numbers_v10.json'), J('numbers_v15.json'); T3 = ('c9', 'c53', 'ser'); P9 = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; out = {}
# ---- pixels on the animal. Box side after resizing = input side / (1 + 2α): 224 px at 0.15 gives 172; 224 px at 1.00 gives 75; 518 px at 1.00 gives 173
out['box_side'] = {f'{s}_{a}': s / (1 + 2 * a) for s in (224, 518) for a in (.15, 1.)}
out['more_pixels'] = {t: {m: U['N'][m][t]['same_level']['p100'] for m in 'bs'} for t in T3}   # same 100% crop, 75 to 173 pixels
out['more_background'] = {t: {m: U['518'][m][t]['same_size'] for m in 'bs'} for t in T3}   # about the same 172 pixels, crop from 15% to 100%
out['big_images_15'] = {t: {m: U['N'][m][t]['same_level']['p15'] for m in 'bs'} for t in T3}   # same 15% crop, input from 224 to 518
# ---- gap between the two image sets at 100%, adding the jackknife error of the ten Caltech training locations
def pool(m):
    q = N['ser']['over_caltech']['new_crop'][m]; se = [(z['kt95'][1] - z['avg']) / stats.t.ppf(.975, z['n'] - 1) for z in (N['ser'][m]['n_p15']['p100'], N['c53'][m]['n_p15']['p100'])]; jk = U['S'][m]['bench']['p100']['jackknife']; s = (se[0] ** 2 + se[1] ** 2 + jk ** 2) ** .5; df = s ** 4 / (se[0] ** 4 / 43 + se[1] ** 4 / 52 + jk ** 4 / 9); h = stats.t.ppf(.975, df) * s; return dict(avg=q['avg'], kt95=[q['avg'] - h, q['avg'] + h], reject=df, p=float(2 * stats.t.sf(q['avg'] / s, df)))
out['shift_bench'] = {m: pool(m) for m in 'bsr'}
# ---- shortfall from the best width of every network, four main networks × three groups of locations. The best level is read from the test set itself, so it is optimistic
R = {v: [max(N[t][m]['acc'].values()) - N[t][m]['acc'][v] for t in T3 for m in 'bsrc'] for v in P9}; out['shortfall'] = {v: dict(avg=float(np.mean(r)), large=float(max(r))) for v, r in R.items()}
# ---- full frame without cropping (run 2, three networks, Caltech only); box side when the whole image is resized to 224 px
nk = lambda m, t: A(2, f'pred2_{m}_full.npy')[:, i9] if t == 'c9' else A(2, f'new_{m}_full.npy'); right = lambda p, t: (p.astype(int) == y[t]).mean(0)
out['full_frame'] = {t: {m: dict(acc=float(place(t, right(nk(m, t), t)).mean()), n_p15=summary(place(t, right(nk(m, t), t) - right(full(m, 'p15', t), t))), n_p100=summary(place(t, right(nk(m, t), t) - right(full(m, 'p100', t), t)))) for m in 'bsr'} for t in ('c9', 'c53')}
out['full_frame_side'] = {t: float(np.median([224 * (r['box'][2] * r['box'][3] / (r['W'] * r['H'])) ** .5 for r, k in zip(X[t], keep[t]) if k])) for t in ('c9', 'c53')}
(O / 'numbers_v18.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['avg'], *q['kt95'])
print('full frame', {t: {m: ('%.2f' % z['acc'], 'num 15%', s(z['n_p15']), 'num 100%', s(z['n_p100'])) for m, z in q.items()} for t, q in out['full_frame'].items()}, 'box side, median', out['full_frame_side']); print('box side', out['box_side']); [print(k, {t: {m: s(q) for m, q in z.items()} for t, z in out[k].items()}) for k in ('more_pixels', 'more_background', 'big_images_15')]; print('gap between the sets', {m: (s(z), 'p %.3f' % z['p']) for m, z in out['shift_bench'].items()}); print('shortfall from the best level', {v: '%.2f, largest %.2f' % (z['avg'], z['large']) for v, z in out['shortfall'].items()})
