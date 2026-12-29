# Run 6: fine-tuning of the whole network, LoRA, ViT-L, CLIP on Serengeti; pooling several widths.   python analysis_v12.py  ->  numbers_v12.json
import collections, io, itertools, json, sys, zipfile, numpy as np, pandas as pd
from functools import lru_cache
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; G = O.parent; Z = {k: zipfile.ZipFile(O.parent / '2_results' / f'DG11_run{k}.zip') for k in (2, 3, 5, 6)}; name = {k: set(z.namelist()) for k, z in Z.items()}
J = lambda k, t: json.loads(Z[k].read('results/' + t)); A = lambda k, t: np.load(io.BytesIO(Z[k].read('results/' + t))); P9 = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; P5 = ['p0', 'p15', 'p40', 'p60', 'p100']; P4 = ['p0', 'p15', 'p40', 'p100']; W3 = ['p40', 'p60', 'p100']
RG = np.random.default_rng(12).choice(np.array([1, -1], np.int8), size=(200000, 53)).astype(np.float64)
def sign_flip(x):
    n = len(x)
    if n <= 12: return float((np.abs(np.array(list(itertools.product((1, -1), repeat=n))) @ x) >= abs(x.sum()) - 1e-9).mean())
    return float((np.sum(np.abs(RG[:, :n] @ x.astype(np.float64)) >= abs(x.sum()) - 1e-4) + 1) / 200001)
def summary(x, p=False):
    x = np.asarray(x, float); n = len(x); se = stats.sem(x); a, b = stats.t.ppf([.975, .95], n - 1)
    q = dict(avg=float(x.mean()), kt95=[float(x.mean() - a * se), float(x.mean() + a * se)], kt90=[float(x.mean() - b * se), float(x.mean() + b * se)], decline=int((x < -1e-9).sum()), rise=int((x > 1e-9).sum()), n=n); return dict(q, p=sign_flip(x)) if p else q
def welch(a, b): k = stats.ttest_ind(a, b, equal_var=False).confidence_interval(.95); return dict(avg=float(a.mean() - b.mean()), kt95=[float(k.low), float(k.high)])
# ---- crop lists
DS = J(5, 'ds.json'); CL = np.array(sorted({r['cat'] for r in DS})); TE = [r for r in DS if r['split'] != 'train']; Q = J(5, 'ds_new.json'); RS = J(5, 'ds_ser.json'); LS = np.array(sorted({r['cat'] for r in RS if r['split'] == 'train'})); SK = [r for r in RS if r['split'] == 'check']
i9, ic = [np.array([r['split'] == s for r in TE]) for s in ('trans_test', 'cis_test')]; X = dict(c53=Q, c9=[r for r in TE if r['split'] == 'trans_test'], cis=[r for r in TE if r['split'] == 'cis_test'], ser=SK); few = dict(c53=20, c9=1, cis=1, ser=20); KEY = dict(c53='new', c9='gtt', cis='cis', ser='ser')
assert [r['id'] for r in Q] == [r['id'] for r in J(6, 'ds_new.json')] and [r['id'] for r in SK] == [r['id'] for r in J(6, 'ds_ser.json') if r['split'] == 'check'] and [r['id'] for r in X['c9']] == [r['id'] for r in J(6, 'ds_gtt.json')] and [r['id'] for r in X['cis']] == [r['id'] for r in J(6, 'ds_cis.json')]
F = {}
for t, x in X.items():
    cls = LS if t == 'ser' else CL; b = np.array([r['box'] for r in x], float); WH = np.array([[r['W'], r['H']] for r in x], float); H = collections.defaultdict(list); [H[r['img']].append(r) for r in x]; rest = [sum(r['box'][0] - r['box'][2] < q['box'][0] + q['box'][2] / 2 < r['box'][0] + 2 * r['box'][2] and r['box'][1] - r['box'][3] < q['box'][1] + q['box'][3] / 2 < r['box'][1] + 2 * r['box'][3] for q in H[r['img']] if q['id'] != r['id']) for r in x]
    F[t] = pd.DataFrame(dict(loc=[str(r['loc']) for r in x], seq=[r['seq'] for r in x], y=np.searchsorted(cls, [r['cat'] for r in x]), others=[r['others'] for r in x] if t == 'ser' else rest, mix=(b[:, 0] >= b[:, 2]) & (b[:, 0] + 2 * b[:, 2] <= WH[:, 0]) & (b[:, 1] >= b[:, 3]) & (b[:, 1] + 2 * b[:, 3] <= WH[:, 1])))
    F[t]['keep'] = F[t]['loc'].map(F[t].groupby('loc').size()) >= few[t]
big = {tuple(z) for z in json.loads((O / 'image_size_serengeti.json').read_text(encoding='utf-8'))['run_big_images']}; run = lambda r: (r['loc'], *np.array(r['img'].split('/'))[[0, 2]]); F['ser']['big'] = [run(r) in big for r in SK]
def place(t, a, mask=None, k=None):   # mean per location over the main locations; mask selects crops, k is the minimum number of crops after the selection
    f = F[t]; m = f.keep.to_numpy() if mask is None else f.keep.to_numpy() & np.asarray(mask); s = pd.Series(np.asarray(a, float)[m] * 100).groupby(f['loc'].to_numpy()[m]); return s.mean()[s.size() >= (k or 1)]
# ---- predicted labels (seed × crop), numbered by the classes of each bench
@lru_cache(None)
def nh(m, v, t):
    if m in 'SRC': n = [f'ft_{m.lower()}_{"ser" if t == "ser" else "cal"}_{v}_{s}.npz' for s in range(3)]; return np.array([A(6, x)[f'label_{KEY[t]}'] for x in n if 'results/' + x in name[6]])
    if m in 'xyvl' and f'results/e6_{m}_{v}.npy' in name[6] and t == 'ser': return A(6, f'e6_{m}_{v}.npy')
    if m == 'v': return A(6, f'{"m6" if t == "c53" else "p6"}_v_{v}.npy')
    if m in 'xyl': a = A(5, f'{"m5" if t == "c53" else "p5"}_{m}_{v}.npy'); return a if a.shape[1] == len(X[t]) else a[:, i9]
    if t == 'ser': return A(5, f'e5_{m}_{v}.npy')
    k = 3 if m == 'c' else 2
    if t == 'c53': return A(k, f'new_{m}_{v}.npy')
    p = G / '2_results' / 'run1' / 'results' / f'pred_{m}_{v}.npy'; a = np.load(p) if m != 'c' and p.exists() else A(k, f'pred2_{m}_{v}.npy'); return a[:, i9 if t == 'c9' else ic]
xs = lambda m, v, s, t: A(6, f'ft_{m.lower()}_{"ser" if t == "ser" else "cal"}_{v}_{s}.npz')[KEY[t]].astype(np.float32)
def right(m, v, t, seed=None): a = nh(m, v, t) == F[t].y.to_numpy(); return a[:seed].mean(0)
def ch(m, v, t, u='p15'): n = min(len(nh(m, v, t)), len(nh(m, u, t))); return right(m, v, t, n) - right(m, u, t, n)   # same number of seeds at both levels
def vote(M):   # M[0] is the 15% level; ties at the highest vote count follow M[0]
    n = M[0].size; D = np.zeros((n, 32), np.int8); a = np.arange(n); [np.add.at(D, (a, x), 1) for x in M]; upper = (D == D.max(1, keepdims=True)).sum(1) > 1; return np.where(upper, M[0], D.argmax(1))
level = lambda m, t: P9 if m in 'bsrc' or (m == 'l' and t != 'ser') else P5; after = lambda V: ['p15'] + [v for v in V if v != 'p15']
@lru_cache(None)
def majority(m, t, styles, v0='p15'):   # share correct over 10 seeds of: 'width' the widths with the same seed; 'seed' the same number of different seeds at one width v0
    y = F[t].y.to_numpy(); V = after(level(m, t)); return np.mean([vote([nh(m, v, t)[s] for v in V] if styles == 'width' else [nh(m, v0, t)[(s + j) % 10] for j in range(len(V))]) == y for s in range(10)], 0)
@lru_cache(None)
def pool(m, t): y = F[t].y.to_numpy(); return np.mean([sum(xs(m, v, s, t) for v in P4).argmax(1) == y for s in range(3)], 0)
@lru_cache(None)
def pool4(m, t): return (sum(xs(m, 'p15', s, t) for s in range(4)).argmax(1) == F[t].y.to_numpy()).astype(float)
out = {'n': {t: int(F[t][F[t].keep]['loc'].nunique()) for t in X}}; assert out['n'] == dict(c53=53, c9=9, cis=10, ser=44)
# ---- Table 2: all networks
B = out['table2'] = {}
for m in 'sbvrlcSRC':
    B[m] = {}
    for t in ('c53', 'c9', 'ser'):
        n_ = min(len(nh(m, 'p100', t)), len(nh(m, 'p15', t))); q = B[m][t] = dict(acc=float(place(t, right(m, 'p15', t, n_)).mean()), m100=summary(place(t, ch(m, 'p100', t))), seed=n_)
        if m in 'SR': g, g0, q['level'] = pool(m, t), pool4(m, t), 4
        elif m != 'C': g, g0, q['level'] = majority(m, t, 'width'), majority(m, t, 'seed'), len(level(m, t))
        else: continue
        q |= dict(pool=summary(place(t, g) - place(t, right(m, 'p15', t))), over_seed=summary(place(t, g) - place(t, g0)), seed_pool=summary(place(t, g0) - place(t, right(m, 'p15', t))))
# ---- G: H5, H6 and the parts that are only reported
out['G'] = {m: {t: {v: summary(place(t, ch(m, v, t)), 1) for v in ('p0', 'p40', 'p100')} | {'n_rows_table': {v: summary(place(t, ch(m, v, t)) - place(t, ch(m.lower(), v, t))) for v in ('p0', 'p40', 'p100')}, 'acc': float(place(t, right(m, 'p15', t)).mean()), 'acc_old': float(place(t, right(m.lower(), 'p15', t)).mean())} for t in X} for m in 'SR'}
tp = {'H5': [place('c53', ch(m, 'p100', 'c53')) for m in 'SR'], 'H6': [place(t, pool(m, t)) - place(t, right(m, 'p15', t)) for m in 'SR' for t in ('c53', 'ser')]}; ph = {}
for h, head in (('H5', -1), ('H6', 1)): ph[h] = 1. if any(head * x.mean() <= 0 for x in tp[h]) else max(sign_flip(x.to_numpy()) for x in tp[h])
a, b = sorted(ph, key=ph.get); hm = {a: min(1, 2 * ph[a])}; hm[b] = max(hm[a], ph[b]); out['hypotheses'] = {h: dict(p=ph[h], p_holm=hm[h], ok=hm[h] < .05) for h in ph}
out['alone_retrain'] = {m: welch(*[place(t, ch(m, 'p100', t), F[t].others == 0, 10) for t in ('ser', 'c53')]) for m in 'SR'}; out['over_caltech_retrain'] = {m: welch(*[place(t, ch(m, 'p100', t)) for t in ('ser', 'c53')]) for m in 'SRC'}
out['lora'] = {t: summary(place(t, ch('C', 'p100', t)) - place(t, ch('c', 'p100', t))) for t in ('c53', 'c9', 'ser')}; out['lora_seed'] = [float((place('ser', (nh('C', 'p100', 'ser')[s] == F['ser'].y.to_numpy()) * 1. - (nh('C', 'p15', 'ser')[s] == F['ser'].y.to_numpy()))).mean()) for s in range(2)]
# ---- H: 518 px images; the animal has the same number of pixels at (15%, 224) and (100%, 518)
out['518'] = {b_: {t: dict(m100=summary(place(t, ch(a_, 'p100', t))), same_size=summary(place(t, right(a_, 'p100', t)) - place(t, right(b_, 'p15', t)))) for t in ('c53', 'c9', 'ser')} for a_, b_ in (('x', 'b'), ('y', 's'))}
# ---- I, K: W, and the comparison with BioCLIP 2
Wm = lambda m, t: np.mean([ch(m, v, t) for v in W3], 0); out['W'] = {m: {t: summary(place(t, Wm(m, t))) for t in ('c53', 'c9', 'ser')} for m in 'bsrvlc'}; out['bio_over'] = {m: {t: summary(place(t, Wm('c', t)) - place(t, Wm(m, t))) for t in ('c53', 'c9', 'ser')} for m in 'vl'}
out['vitl'] = {t: {v: summary(place(t, ch('v', v, t))) for v in ('p0', 'p40', 'p60', 'p100')} for t in ('c53', 'c9', 'ser')}; out['acc'] = {m: {t: {v: float(place(t, right(m, v, t)).mean()) for v in P5} for t in ('c53', 'ser')} for m in 'bsvrlc'}
# ---- Table 4: ways of choosing the width, mean of the four networks of the paper
V8, V10, V7 = [json.loads((O / f'numbers_{t}.json').read_text(encoding='utf-8')) for t in ('v8', 'v10', 'v7')]; CH = {k: V7['rule'][k]['choose'] for k in ('bench_loc', 'cis_val', 'trans_val')}; M4 = 'bsrc'; avg4 = lambda f: np.mean([f(m) for m in M4], 0); q4 = out['table4'] = {}
for t in ('c53', 'c9', 'ser'):
    easy = V10['ser']['choose'] if t == 'ser' else CH['bench_loc']; C15, CD, CP = [avg4(f) for f in (lambda m: place(t, right(m, 'p15', t)), lambda m: place(t, right(m, easy[m], t)), lambda m: place(t, majority(m, t, 'width')))]; q4[t] = dict(choose=easy, fixed=float(C15.mean()), easy_separate=float(CD.mean()), vote=float(CP.mean()), easy_over_15=summary(CD - C15), vote_over_15=summary(CP - C15), vote_over_easy=summary(CP - CD), vote_over_seed=summary(CP - avg4(lambda m: place(t, majority(m, t, 'seed')))), vote_over_seed_choose=summary(CP - avg4(lambda m: place(t, majority(m, t, 'seed', easy[m])))))
    if t != 'ser': q4[t] |= {k: float(avg4(lambda m: place(t, right(m, CH[k][m], t))).mean()) for k in ('trans_val', 'cis_val')} | {'easy_over_' + k: summary(CD - avg4(lambda m: place(t, right(m, CH[k][m], t)))) for k in ('trans_val', 'cis_val')}
# ---- robustness checks
f, s = F['c53'], F['ser']; nS = lambda t: F[t].groupby('loc').seq.transform('nunique') >= 20; bench8 = ~s['loc'].isin(set(s[s.big]['loc']))
out['side_of'] = {'mix': {t: {m: summary(place(t, ch(m, 'p100', t), F[t].mix, 10)) for m in M4} for t in ('c53', 'ser')}, 'seq20': {t: {m: summary(place(t, ch(m, 'p100', t), nS(t))) for m in M4} for t in ('c53', 'ser')}, 'big_image_set': {m: summary(place('ser', ch(m, 'p100', 'ser'), bench8)) for m in M4} | {'W_c': summary(place('ser', Wm('c', 'ser'), bench8))}, 'background_alone': {m: summary(place('ser', right(m, 'p100', 'ser') - (A(5, f'e5_{m}_k100.npy') == s.y.to_numpy()).mean(0), s.others == 0, 10)) for m in M4}}
out['big_images'] = dict(crop=sum(run(r) in big for r in RS), total=len(RS), check_loc=int(s[s.big]['loc'].nunique()), main=int(s[s.big & s.keep]['loc'].nunique()))
D = {(m, v): A(3 if m == 'c' else 2, f'lrsearch_{m}_{v}.npy').astype(float)[..., len(TE):] / 10 for m in M4 for v in ['p15'] + W3}; out['speed'] = {m: {n: [float(min(z)), float(max(z))] for n, z in (('m100', [place('c53', D[m, 'p100'][e, l] - D[m, 'p15'][e, l]).mean() for e in range(2) for l in range(4)]), ('W', [place('c53', np.mean([D[m, v][e, l] for v in W3], 0) - D[m, 'p15'][e, l]).mean() for e in range(2) for l in range(4)]))} for m in M4}
def f1(m, v, t):
    k = F[t].keep.to_numpy(); y = F[t].y.to_numpy()[k]; lp = [c for c in np.unique(y) if (y == c).sum() >= 20]; P = nh(m, v, t)[:, k]; return np.array([np.mean([2 * ((p == c) & (y == c)).sum() / ((p == c).sum() + (y == c).sum()) for p in P]) for c in lp]) * 100
out['f1'] = {t: {m: dict(avg=float((f1(m, 'p100', t) - f1(m, 'p15', t)).mean()), worse=int(((f1(m, 'p100', t) - f1(m, 'p15', t)) < 0).sum()), cls=len(f1(m, 'p15', t))) for m in M4} for t in ('c53', 'ser')}
out['lr'] = {f'{m}_{b_}': {float(z['lr']): float(z['point']) for l in name[6] if l.startswith(f'results/lr_{m}_{b_}_') for z in [J(6, l[8:])]} for m in 'sr' for b_ in ('cal', 'ser')}; out['head'] = {l[13:-5]: J(6, l[8:]) for l in sorted(name[6]) if l.startswith('results/head_')}; out['head_shift'] = max(abs(z['run_6'] - z['run_before']) for z in out['head'].values())
for h, z in J(6, 'tk6.json')['hypotheses'].items(): out['hypotheses'][h] |= dict(p_compute_refit=hm[h], p=z['p'], p_holm=z['p_holm'])   # the paper reports the p of the notebook (the sign flips run when the results were opened); the recomputed p is a check only
(O / 'numbers_v12.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
# ---- in
q_ = lambda q: f"{q['avg']:+.2f} [{q['kt95'][0]:+.2f}; {q['kt95'][1]:+.2f}]"
def show(z, d=0, n=''):
    if isinstance(z, dict) and 'kt95' in z: print(' ' * d + n, q_(z), f"lower {z['decline']} higher {z['rise']} / {z['n']}" if 'n' in z else '', 'p %.4f' % z['p'] if 'p' in z else '')
    elif isinstance(z, dict): print(' ' * d + n); [show(w, d + 2, str(k)) for k, w in z.items()]
    else: print(' ' * d + n, z)
for k, z in out.items(): show(z, 0, k) if k != 'head' else None
# ---- compared with the summary file of the notebook
K = J(6, 'tk6.json'); wrong = []; night = 0; big_ = 0.   # the notebook takes labels after rounding the probabilities to float16, here the labels saved before rounding are used, hence deviations of a few hundredths of a point
def num(n, a, b, e=.03): global night, big_; night += 1; big_ = max(big_, abs(a - b)); abs(a - b) > e and wrong.append((n, a, b))
for m in 'SR':
    for t in X:
        k = K['G_' + m.lower()][KEY[t]]
        for v in ('p0', 'p40', 'p100'): [num((m, t, v), out['G'][m][t][v]['kt95'][i], k['n_p15'][v]['kt95'][i]) for i in (0, 1)]; num((m, t, v, 'fr'), out['G'][m][t]['n_rows_table'][v]['avg'], k['n_rows_table'][v]['avg'])
        if t != 'cis': num((m, t, 'pool'), B[m][t]['pool']['avg'], k['pool']['avg']); num((m, t, 'ctl'), B[m][t]['over_seed']['avg'], k['control']['avg'])
for h in ph: num(h, hm[h], K['hypotheses'][h]['p_holm'], .004)
for m, n in (('x', 'b'), ('y', 's')): num('H', out['518'][n]['ser']['same_size']['avg'], K['H_' + m]['same_size']['avg']); num('H', out['518'][n]['ser']['m100']['avg'], K['H_' + m]['loss_518']['avg'])
for t in ('c53', 'c9', 'ser'): num('K', out['W']['v'][t]['avg'], K['K_v'][KEY[t]]['W']['avg']); num('L', B['C'][t]['m100']['avg'], K['L'][KEY[t]]['p100']['avg'])
num('I', out['W']['l']['ser']['avg'], K['I_l']['ser']['W']['avg']); print('compared with tk6.json:', night, 'numbers, largest deviation %.3f points, above 0.03:' % big_, len(wrong), wrong[:6])
