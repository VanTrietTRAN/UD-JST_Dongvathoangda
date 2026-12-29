# Run 5: Serengeti, MegaDetector boxes, CLIP, background from another location, 518 px images, source of the BioCLIP 2 training images.   python analysis_v10.py  ->  numbers_v10.json
import io, itertools, json, sys, zipfile, collections, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; G = O.parent
Z = {k: zipfile.ZipFile(O.parent / '2_results' / f'DG11_run{k}.zip') for k in (2, 3, 5)}
J = lambda k, t: json.loads(Z[k].read('results/' + t)); A = lambda k, t: np.load(io.BytesIO(Z[k].read('results/' + t)))
P9 = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; WIDTH = P9[4:]; W3 = ['p40', 'p60', 'p100']; M4 = 'bsrc'; out = {}; E0 = 1e-9
RG = np.random.default_rng(10).choice(np.array([1, -1], np.int8), size=(200000, 53)).astype(np.float64)

def sign_flip(x):
    n = len(x)
    if n <= 12: return float((np.abs(np.array(list(itertools.product((1, -1), repeat=n))) @ x) >= abs(x.sum()) - 1e-9).mean())
    return float((np.sum(np.abs(RG[:, :n] @ x.astype(np.float64)) >= abs(x.sum()) - 1e-4) + 1) / 200001)
def summary(x, p=True):
    x = np.asarray(x, float); n = len(x); se = stats.sem(x); a, b = stats.t.ppf([.975, .95], n - 1)
    q = dict(avg=float(x.mean()), half=float(a * se), kt95=[float(x.mean() - a * se), float(x.mean() + a * se)], kt90=[float(x.mean() - b * se), float(x.mean() + b * se)], decline=int((x < -E0).sum()), rise=int((x > E0).sum()), n=n)
    return dict(q, p=sign_flip(x)) if p else q
def holm(q, ks):
    c = 0
    for i, k in enumerate(sorted(ks, key=lambda k: q[k]['p'])): c = max(c, min(1, (len(ks) - i) * q[k]['p'])); q[k]['p_holm'] = c
def welch(a, b): r = stats.ttest_ind(a, b, equal_var=False); k = r.confidence_interval(.95); return dict(avg=float(a.mean() - b.mean()), kt95=[float(k.low), float(k.high)], p=float(r.pvalue))
def other_rest(X):   # number of other animals whose box center lies inside the 100% window
    H = collections.defaultdict(list); [H[r['img']].append(r) for r in X]; cell = []
    for r in X: x, y, w, h = r['box']; cell.append(sum(x - w < q['box'][0] + q['box'][2] / 2 < x + 2 * w and y - h < q['box'][1] + q['box'][3] / 2 < y + 2 * h for q in H[r['img']] if q['id'] != r['id']))
    return np.array(cell)

# ---- data frame: one row per crop, one column per crop style (share correct over 10 seeds)
DS = J(5, 'ds.json'); CL = sorted({r['cat'] for r in DS}); T = [r for r in DS if r['split'] != 'train']; Q = J(5, 'ds_new.json'); R = J(5, 'ds_ser.json'); TR, S = [[r for r in R if r['split'] == s] for s in ('train', 'check')]; LS = np.array(sorted({r['cat'] for r in TR}))
def box(X, cls, fname, styles):
    y = np.array([r['cat'] for r in X]); b = np.array([r['box'] for r in X], float); D = dict(loc=[str(r['loc']) for r in X], cat=y, others=other_rest(X), box_px=np.sqrt(b[:, 2] * b[:, 3]) * 1024 / np.array([max(r['W'], r['H']) for r in X]), hour=[int(r['date'][11:13]) for r in X])
    D |= {m + v: 100 * (np.array(cls)[fname(m, v)] == y).mean(0) for m, v in styles}; F = pd.DataFrame(D); F['night'] = (F.hour < 6) | (F.hour >= 19); return F
KT = ['k100', 'd100', 'k40', 'd40', 'k60', 'd60']; box_px = lambda k, t: ('results/' + t) in Z[k].namelist()
def old(k, head): return lambda m, v: A(k(m), f'{head}_{m}_{v}.npy')
def pred_old(m, v):   # CIS/TRANS Test: nine levels in run 1 (first three networks) and run 3 (BioCLIP 2); splitting conditions in runs 2/3
    if m == 'c': return A(3, f'pred2_c_{v}.npy')
    p = G / '2_results' / 'run1' / 'results' / f'pred_{m}_{v}.npy'; return np.load(p) if p.exists() else A(2, f'pred2_{m}_{v}.npy')
results_new = lambda m, v: A(3 if m == 'c' else 2, f'new_{m}_{v}.npy')
C53 = box(Q, CL, results_new, [(m, v) for m in M4 for v in P9 + ['k100', 'd100']]); CT = box(T, CL, pred_old, [(m, v) for m in M4 for v in P9 + ['k100', 'd100']]); CT['split'] = [r['split'] for r in T]; C9 = CT[CT.split == 'trans_test'].reset_index(drop=True)
SE = box(S, LS, lambda m, v: A(5, f'e5_{m}_{v}.npy'), [(m, v) for m in M4 for v in P9 + ['k100', 'd100']]); bs = np.array([r['others'] for r in S]); assert (SE.others <= bs).all(); print('accompanying animals: the list counts all boxes of the image; counting only selected crops misses some in', int((SE.others < bs).sum()), 'crops'); SE['others'] = bs
def place(F, a, b=None, few=20): g = F.groupby('loc'); x = g[a].mean() - (g[b].mean() if b else 0); return x[g.size() >= few]
SUBSET = {'c9': (C9, 1), 'c53': (C53, 20), 'ser': (SE, 20)}; loc = lambda F, few: F[F['loc'].map(F.groupby('loc').size()) >= few]
for m in M4:
    for F, _ in SUBSET.values(): F[m + 'W'] = F[[m + v for v in W3]].mean(axis=1) - F[m + 'p15']; F[m + 'M'] = F[m + 'p100'] - F[m + 'p15']; F['0'] = 0.

# ---- E and the matching part on Caltech
for t, (F, few) in SUBSET.items():
    out[t] = {'n': int((F.groupby('loc').size() >= few).sum())}
    for m in M4:
        q = {v: summary(place(F, m + v, m + 'p15', few)) for v in P9 if v != 'p15'}; holm(q, WIDTH)
        out[t][m] = dict(acc={v: float(place(F, m + v, None, few).mean()) for v in P9}, n_p15=q, W=summary(place(F, m + 'W', None, few)), split_parts={n: summary(place(F, m + a, m + b, few), 0) for n, a, b in (('detail', 'd100', 'p15'), ('small_size', 'k100', 'd100'), ('background', 'p100', 'k100'), ('total', 'p100', 'p15'))}, pool={v: float((F[m + v] - F[m + 'p15']).mean()) for v in P9})
s = out['ser']; g = {'H3': dict(s['c']['W']), 'H4': dict(s['c']['n_p15']['p0'])}; holm(g, ['H3', 'H4']); s['hypotheses'] = g; assert g['H3']['p_holm'] < .05 and g['H3']['avg'] > 0 and g['H4']['p_holm'] < .05 and g['H4']['avg'] < 0
X = loc(SE, 20); two = lambda q, F, c: summary(q(F), 0)
s['over_net'] = {m: summary(place(SE.assign(z=SE.cW - SE[m + 'W']), 'z')) for m in 'bsr'}; s['over_acc'] = {v: {m: summary(place(SE, 'c' + v, m + v)) for m in 'bsr'} for v in ('p15', 'p100')}
# herds: within every location that has at least 10 crops of each kind
n0, n1 = [X[k].groupby('loc').size() for k in (X.others == 0, X.others > 0)]; L2 = [l for l in X['loc'].unique() if min(n0.get(l, 0), n1.get(l, 0)) >= 10]; L2.sort(); s['herd_together'] = {'n': len(L2)}
for m in M4:
    for c in 'MW': a, b = [X[k].groupby('loc')[m + c].mean()[L2] for k in (X.others == 0, X.others > 0)]; s['herd_together'].setdefault(m, {})[c] = dict(alone=summary(a, 0), with_others=summary(b, 0), diff=summary(a - b, 0))
s['with_others'] = {t: float(100 * (F.others > 0).mean()) for t, (F, _) in SUBSET.items()}; s['night'] = {t: float(100 * F.night.mean()) for t, (F, _) in SUBSET.items()}
# single animals: Serengeti against the 53 Caltech locations, locations with at least 10 crops of that kind
XC = loc(C53, 20); mm = lambda F: F[F.others == 0]; diff = lambda f, c='M': {m: welch(place(f(X), m + c, None, 10), place(f(XC), m + c, None, 10)) for m in M4}   # only the locations of the main analysis (44 and 53)
s['over_caltech'] = {'new_crop': {m: welch(place(SE, m + 'M'), place(C53, m + 'M')) for m in M4}, 'alone': diff(mm), 'day': diff(lambda F: mm(F)[~mm(F).night]), 'night': diff(lambda F: mm(F)[mm(F).night])}
s['over_caltech_background'] = {m: welch(place(SE, m + 'p100', m + 'k100'), place(C53, m + 'p100', m + 'k100')) for m in M4}; s['over_caltech_small'] = {m: welch(place(SE, m + 'k100', m + 'd100'), place(C53, m + 'k100', m + 'd100')) for m in M4}
s['over_caltech_background_mm'] = {m: welch(place(mm(X), m + 'p100', m + 'k100', 10), place(mm(XC), m + 'p100', m + 'k100', 10)) for m in M4}
s['by_size'] = {t: {f'{a}-{b}': {m: summary(place(k, m + 'M', None, 10), 0) for m in M4} | {'crop': len(k)} for a, b in ((0, 64), (64, 128), (128, 256), (256, 2000)) for k in [mm(F)[(mm(F).box_px >= a) & (mm(F).box_px < b)]]} for t, F in (('ser', X), ('c53', XC))}
s['median_size'] = {t: float(F.box_px.median()) for t, (F, _) in SUBSET.items()}
# number of training locations, and selection of the width on held-out locations
ytr = np.array([r['cat'] for r in TR]); ltr = np.array([str(r['loc']) for r in TR]); y = np.array([r['cat'] for r in S]); s['n_learn_loc'], s['choose'], s['inside'] = {}, {}, {}
for m in M4:
    z = A(5, f'ser_{m}.npz'); V = [str(v) for v in z['styles']]; D = {cell: 100 * (LS[z[cell]] == y).mean(2) for cell in ('group', 'turn')}; H = {'p100': [], 'W': []}
    for g4 in range(4):
        gi = [set(pd.Series(ytr[np.array([r[cell] for r in TR]) == g4]).value_counts().loc[lambda n: n >= 10].index) for cell in ('group', 'turn')]; k = np.isin(y, list(gi[0] & gi[1])) & SE['loc'].isin(X['loc'].unique()).to_numpy()
        for t in H: H[t].append(pd.concat([pd.Series(((D[cell][g4][V.index('p100')] if t == 'p100' else np.mean([D[cell][g4][V.index(v)] for v in W3], 0)) - D[cell][g4][V.index('p15')])[k]).groupby(SE['loc'].to_numpy()[k]).mean() for cell in ('group', 'turn')], axis=1, keys=['few', 'many']))
    s['n_learn_loc'][m] = {t: {n: summary(pd.concat([f_(h) for h in H[t]], axis=1).dropna().mean(axis=1), 0) for n, f_ in (('few', lambda h: h['few']), ('many', lambda h: h['many']), ('diff', lambda h: h['few'] - h['many']))} for t in H}
    cell = pd.DataFrame(100 * z['inside'].mean(1).T, columns=V); nl = pd.Series(ltr).value_counts(); w = cell.groupby(ltr).mean()[nl.sort_index().ge(20).to_numpy()].mean(); s['inside'][m] = {v: float(w[v]) for v in V}; s['choose'][m] = w.idxmax()
ch = s['choose']; s['choose_over'] = {n: summary(np.mean([place(SE, m + ch[m], m + 'p15') for m in ms], 0)) for n, ms in (('four', M4), ('three', 'bsr'))}; s['choose_acc'] = float(np.mean([place(SE, m + ch[m]).mean() for m in M4])); s['fixed_acc'] = float(np.mean([place(SE, m + 'p15').mean() for m in M4])); s['fixed_new'] = {v: float(np.mean([place(SE, m + v).mean() for m in M4])) for v in P9}
# Table 1: Serengeti, ViT-B at 15%, pooled over all crops
P = LS[A(5, 'e5_b_p15.npy')]; a = 100 * (P == y).mean(1); lp = [c for c in LS if (y == c).sum() >= 20]
def f1(P, y, lp): return float(np.mean([np.mean([2 * ((p == c) & (y == c)).sum() / ((p == c).sum() + (y == c).sum()) for c in lp]) for p in P]))
kb = SE['loc'].isin(X['loc'].unique()).to_numpy(); s['table1'] = {n: dict(location=len({r['loc'] for r in x}), crop=len(x), image=len({r['img'] for r in x}), seq=len({r['seq'] for r in x}), species=len({r['cat'] for r in x})) for n, x in (('learn', TR), ('check', S), ('check44', [r for r, k in zip(S, kb) if k]))}
lk = [c for c in LS if (y[kb] == c).sum() >= 20]; a = 100 * (P[:, kb] == y[kb]).mean(1); s['table1']['check44'] |= dict(acc=float(a.mean()), sd=float(a.std(ddof=1)), f1=f1(P[:, kb], y[kb], lk), n_classes=len(lk))
s['f1'] = {}
for m in M4: f_ = {v: 100 * f1(LS[A(5, f'e5_{m}_{v}.npy')][:, kb], y[kb], lk) for v in ('p0', 'p15', 'p100')}; s['f1'][m] = {v: f_[v] - f_['p15'] for v in f_} | {'acc15': f_['p15']}
# ---- F: MegaDetector boxes
s = out['device'] = {}
for t, device, head, F0, X0, few in (('c53', J(5, 'ds_newm.json'), 'v5', C53, Q, 20), ('c9', [r for r in J(5, 'ds_corem.json') if r['split'] == 'trans_test'], 'u5', C9, [r for r in T if r['split'] == 'trans_test'], 1)):
    styles = [(m, v) for m in M4 for v in P9 if box_px(5, f'{head}_{m}_{v}.npy')]; F = box(device, CL, lambda m, v: A(5, f'{head}_{m}_{v}.npy'), styles); why = {str(r['id']): i for i, r in enumerate(X0)}; T0 = F0.iloc[[why[str(r['id'])] for r in device]].reset_index(drop=True); s[t] = {'match': [len(device), len(X0)], 'n': int((F.groupby('loc').size() >= few).sum()), 'iou_of': float(np.median([r['iou_of'] for r in device]))}
    for m in M4:
        for D in (F, T0): D[m + 'W'] = D[[m + v for v in W3 if m + v in D and (m, v) in styles]].mean(axis=1) - D[m + 'p15']
        s[t][m] = {v: dict(device=summary(place(F, m + v, m + 'p15', few)), hand=summary(place(T0, m + v, m + 'p15', few), 0), diff=summary(place(F, m + v, m + 'p15', few) - place(T0, m + v, m + 'p15', few), 0)) for v in P9 if (m, v) in styles and v != 'p15'} | ({'W': dict(device=summary(place(F, m + 'W', None, few)), hand=summary(place(T0, m + 'W', None, few), 0))} if m == 'c' else {})
s['learn'] = [len([r for r in J(5, 'ds_corem.json') if r['split'] == 'train']), sum(r['split'] == 'train' for r in DS)]
# ---- A, B, C
yq = np.array([r['cat'] for r in Q]); yt = np.array([r['cat'] for r in T]); ts = (CT.split == 'trans_test').to_numpy(); get = lambda head, m, v, y_: 100 * (np.array(CL)[A(5, f'{head}_{m}_{v}.npy')] == y_).mean(0); names = [n for n in Z[5].namelist()]
def col(m, v):   # (53 locations, 9 locations); whether a p5_ file covers TRANS Test only or all CCT-20 sets is recognized by its length
    a = A(5, f'm5_{m}_{v}.npy'); b = A(5, f'p5_{m}_{v}.npy'); yb = yt if b.shape[1] == len(yt) else yt[ts]; B = 100 * (np.array(CL)[b] == yb).mean(0); return 100 * (np.array(CL)[a] == yq).mean(0), B[ts] if len(B) == len(yt) else B
for m, vs in [('l', P9 + ['k100', 'd100', 'n100', 's100', 't100']), ('x', ['p15', 'p100']), ('y', ['p15', 'p100'])] + [(m, ['n100', 's100', 't100']) for m in M4]:
    for v in vs: C53[m + v], C9[m + v] = col(m, v)
duo = lambda a, b: {'c53': summary(place(C53, a, b)), 'c9': summary(place(C9, a, b, 1))}
for F in (C53, C9): F['lW'] = F[['l' + v for v in W3]].mean(axis=1) - F.lp15; F['clW'] = F.cW - F.lW
out['clip'] = {'W': duo('lW', None), 'bio_over': duo('clW', None), 'background': duo('lp100', 'lk100'), 'small': duo('lk100', 'ld100'), 'n_p15': {v: duo('l' + v, 'lp15') for v in P9 if v != 'p15'}}
out['background_foreign'] = {m: {'foreign-gray': duo(m + 'n100', m + 'k100'), 'right-foreign': duo(m + 't100', m + 'n100'), 'true-gray': duo(m + 'p100', m + 'k100'), 'same_cam-gray': duo(m + 's100', m + 'k100')} for m in M4 + 'l'}
out['518'] = {}
for a, b, n in (('x', 'b', 'ViT-B'), ('y', 's', 'ViT-S')):
    for F in (C53, C9): F[a + 'do'] = (F[a + 'p100'] - F[a + 'p15']) - (F[b + 'p100'] - F[b + 'p15'])
    out['518'][b] = {'100': duo(a + 'p100', a + 'p15'), 'measured': duo(a + 'do', None)}
D5 = J(5, 'source.json'); out['source'] = {k: D5[k] for k in ('n_rows', 'dup_name', 'serengeti', 'no_publisher')} | {'camera_trap': sum(D5['camera_trap'].values())}
(O / 'numbers_v10.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')

# ---- print, and compare with the summary file of the notebook
q_ = lambda q: f"{q['avg']:+.2f} [{q['kt95'][0]:+.2f}; {q['kt95'][1]:+.2f}]"; s = out['ser']; N = {'b': 'ViT-B', 's': 'ViT-S', 'r': 'ResNet-50', 'c': 'BioCLIP 2'}
for t in SUBSET:
    print(f'\n== {t}, {out[t]["n"]} locations')
    for m in M4: z = out[t][m]; print(' ', N[m], f"15%: {z['acc']['p15']:.2f}% | W {q_(z['W'])} positive {z['W']['rise']}"); [print('     ', v, q_(q), 'lower', q['decline'], 'higher', q['rise'], '90%% bound %+.2f' % q['kt90'][0], 'p %.4f' % q['p'], 'Holm %.4f' % q['p_holm'] if 'p_holm' in q else '', '| pooled %+.2f' % z['pool'][v]) for v, q in z['n_p15'].items()]; print('      split', {k: q_(q) for k, q in z['split_parts'].items()})
print('\nH3, H4', {k: (q_(v), v['p_holm'], v['rise'], v['decline']) for k, v in s['hypotheses'].items()}); print('BioCLIP 2 over another network, W', {m: q_(q) for m, q in s['over_net'].items()}); print('BioCLIP 2 over another network, accuracy', {v: {m: q_(q) for m, q in z.items()} for v, z in s['over_acc'].items()})
print('herds', s['herd_together']['n'], {m: {k: q_(q) for k, q in s['herd_together'][m]['M'].items()} for m in M4}); print('with other animals %', s['with_others'], 'night %', s['night'], 'median size', s['median_size'])
for k in ('new_crop', 'alone', 'day', 'night'): print('Serengeti − Caltech 53,', k, {m: q_(q) for m, q in s['over_caltech'][k].items()})
print('real background, Serengeti − Caltech', {m: q_(q) for m, q in s['over_caltech_background'].items()}, '| single animal', {m: q_(q) for m, q in s['over_caltech_background_mm'].items()}); print('smaller animal, Serengeti − Caltech', {m: q_(q) for m, q in s['over_caltech_small'].items()})
for t in s['by_size']: [print('size', t, k, z['crop'], {m: q_(z[m]) + f" ({z[m]['n']})" for m in M4}) for k, z in s['by_size'][t].items()]
print('number of training locations', {m: {t: {k: q_(q) for k, q in z.items()} for t, z in w.items()} for m, w in s['n_learn_loc'].items()}); print('selected', s['choose'], {k: q_(q) for k, q in s['choose_over'].items()}, s['choose_acc'], s['fixed_acc']); print('fixed level', s['fixed_new']); print('table 1', s['table1']); print('F1', s['f1'])
for t in ('c53', 'c9'): print('detector boxes', t, out['device'][t]['match'], out['device'][t]['n'], 'overlap %.2f' % out['device'][t]['iou_of']); [print('  ', N[m], {v: q_(q['device']) + ' | hand ' + q_(q['hand']) + ' | 90%% bound %+.2f' % q['device']['kt90'][0] for v, q in out['device'][t][m].items()}) for m in M4]
print('A', {k: {t: q_(q) for t, q in v.items()} for k, v in out['clip'].items() if k != 'n_p15'}); print('B', {m: {k: {t: q_(q) for t, q in v.items()} for k, v in w.items()} for m, w in out['background_foreign'].items()}); print('C', {m: {k: {t: q_(q) for t, q in v.items()} for k, v in w.items()} for m, w in out['518'].items()}); print('D', out['source'])
K, K2 = J(5, 'tk5_ef.json'), J(5, 'tk5.json'); n = shift = 0
def num(a, b, name, e=1e-6):
    global n, shift; n += 1
    if abs(a - b) > e: shift += 1; print('MISMATCH', name, a, b)
for m in M4:
    for v in s[m]['n_p15']: z, w = s[m]['n_p15'][v], K['E'][m]['n_p15'][v]; num(z['avg'], w['avg'], (m, v)); num(z['kt95'][0], w['kt95'][0], (m, v)); num(z['p'], w['p'], (m, v, 'p'), .006); num(z['decline'], w['decline'][0], ('count', m, v), 0)
    for a, b in (('detail', 'detail'), ('small_size', 'small_center_gray'), ('background', 'background_true')): num(s[m]['split_parts'][a]['avg'], K['E'][m]['split_parts'][b]['avg'], (m, a))
    num(s['herd_together'][m]['M']['diff']['avg'], K['E'][m]['herd_together']['p100']['diff']['avg'], (m, 'herd')); num(s['n_learn_loc'][m]['p100']['diff']['avg'], K['E'][m]['n_learn_loc']['p100']['diff']['avg'], (m, 'number of locations')); assert s['choose'][m] == K['E'][m]['choose']['choose']; [num(s['inside'][m][v], K['E'][m]['choose']['by_loc'][v], (m, v, 'selected')) for v in P9]
    for t, u in (('c53', 'new'), ('c9', 'trans_test')):
        for v in K['F'][m]['n_p15']: [num(out['device'][t][m][v][x]['avg'], K['F'][m]['n_p15'][v][u][x]['avg'], (t, m, v, x)) for x in ('device', 'hand', 'diff')]
print('compared with tk5_ef.json:', n, 'numbers, deviation', shift)
