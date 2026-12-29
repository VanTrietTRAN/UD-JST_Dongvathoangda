# Additional comparisons for runs 1 to 4.   python analysis_v8.py  ->  numbers_v8.json
import hashlib, io, json, sys, zipfile, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / '2_results' / f'DG11_run{k}.zip') for k in (2, 3, 4)}; f = float; J = lambda k, t: json.loads(Z[k].read('results/' + t)); A = lambda k, t: np.load(io.BytesIO(Z[k].read('results/' + t)))
P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; M3, M4 = 'bsr', 'bsrc'; RUN = dict(b=2, s=2, r=2, c=3); NEW = 'trans_test'
R, Q = pd.DataFrame(J(3, 'ds.json')), pd.DataFrame(J(3, 'ds_new.json')); CL = sorted(R['cat'].unique()); code = lambda d: d['cat'].map({c: i for i, c in enumerate(CL)}).to_numpy(); T, TR = [R[k].reset_index(drop=True) for k in (R.split != 'train', R.split == 'train')]; g53 = (Q.groupby('loc').id.transform('size') >= 20).to_numpy()
CUT = P + ['k40', 'k60', 'k100', 'd40', 'd60', 'd100']; ND = {'new': (Q, g53, 'new'), NEW: (T, (T.split == NEW).to_numpy(), 'pred2'), 'cis_test': (T, (T.split == 'cis_test').to_numpy(), 'pred2')}; OK = {(a, m, v): (A(RUN[m], f'{a}_{m}_{v}.npy') == y).mean(0) for a, y in (('new', code(Q)), ('pred2', code(T))) for m in M4 for v in CUT}
def place(t, m, *pairs): d, k, a = ND[t]; return 100 * pd.Series(sum(s * OK[a, m, v] for s, v in pairs)[k]).groupby(d['loc'].to_numpy()[k]).mean().to_numpy()
def summary(D): n = len(D); h = stats.t.ppf(.975, n - 1) * stats.sem(D); return dict(avg=f(D.mean()), half=f(h), kt95=[f(D.mean() - h), f(D.mean() + h)])
def duo(a, b, B=20000):   # direct comparison of two groups of locations: Welch and permutation of the group labels
    w = stats.ttest_ind(a, b, equal_var=False); c = w.confidence_interval(); x = np.r_[a, b]; g = np.random.default_rng(5); n = len(a); d = a.mean() - b.mean(); q = np.array([(lambda z: z[:n].mean() - z[n:].mean())(g.permutation(x)) for _ in range(B)]); return dict(diff=f(d), kt95=[f(c.low), f(c.high)], p=f(w.pvalue), p_permutation=f(((np.abs(q) >= abs(d) - 1e-9).sum() + 1) / (B + 1)))
out = {}; out['two_group'] = {'p40': {m: duo(place('new', m, (1, 'p40'), (-1, 'p15')), place(NEW, m, (1, 'p40'), (-1, 'p15'))) for m in M3}, 'background40': {m: duo(place('new', m, (1, 'p40'), (-1, 'k40')), place(NEW, m, (1, 'p40'), (-1, 'k40'))) for m in M3}}
out['small_size'] = {t: {a: {m: summary(place(t, m, (1, 'k' + a), (-1, 'd' + a))) for m in M4} for a in ('40', '60', '100')} for t in ('new', NEW)}
avg = {t: {m: {v: place(t, m, (1, v)).mean() for v in P} for m in M4} for t in ('new', NEW)}; out['largest_loss'] = {t: {v: f(max(max(avg[t][m].values()) - avg[t][m][v] for m in M4)) for v in P} for t in avg}
S7 = json.loads((O / 'numbers_v7.json').read_text(encoding='utf-8')); L = S7['rule']; tbm = lambda t, k, ms: np.mean([place(t, m, (1, L[k]['choose'][m])) for m in ms], 0)
out['rule_number'] = {f'{a}-{b}|{n}': {t: summary(tbm(t, a, ms) - tbm(t, b, ms)) for t in ('new', NEW)} for a, b, ms, n in (('bench_loc', 'fixed', M3, 'first three networks'), ('cis_test', 'bench_loc', M4, 'four networks'))}
# increase of the error rate at 100%: same day, at least 14 days apart, separate locations; and resampling of locations when choosing the width
l = TR['loc'].to_numpy(); out['err_rise'], out['choose_refit'] = {}, {}
def npz(k, t):
    with np.load(io.BytesIO(Z[k].read('results/' + t))) as z: return {a: z[a] for a in z.files}
U = sorted(set(l)); W = np.random.default_rng(1).integers(0, 10, size=(4000, 10))
for m in M4:
    z = npz(RUN[m], f'inside_{m}.npz'); X = {c: z[c][:, :, 0, 0].astype(float).mean(1) for c in ('same_day', 'other_loc')}; v_ = np.array([[x[l == u].mean() for u in U] for x in X['other_loc']]); q = v_[:, W].mean(2).argmax(0); out['choose_refit'][m] = dict(start_40=f(100 * (q >= 6).mean()), frequent={P[i]: f(100 * n / 4000) for i, n in enumerate(np.bincount(q, minlength=9)) if n})
    if m == 'c': continue
    X['way_14'] = npz(4, f'day_{m}.npz')['way_14'].astype(float) / 5; e = {c: [np.array([(1 - x[i])[l == u].sum() for u in U]) for i in (3, 8)] for c, x in X.items()}; r = lambda c, w=slice(None): e[c][1][w].sum(-1) / e[c][0][w].sum(-1) - 1; d = r('way_14', W) - r('other_loc', W); out['err_rise'][m] = {**{c: f(100 * r(c)) for c in e}, 'diff14_loc': f(100 * (r('way_14') - r('other_loc'))), 'kt95': [f(100 * x) for x in np.percentile(d, [2.5, 97.5])], 'choose14': P[int(X['way_14'].mean(1).argmax())]}
# overlap of the shifted boxes, clipped to the image as in the notebook
def iou_of(r):
    z = np.clip(np.random.default_rng(int(hashlib.sha1(str(r['id']).encode()).hexdigest()[:15], 16)).normal(size=4), -2.5, 2.5) * .10; x, y, w, h = r['box']; w2, h2 = w * np.exp(z[2]), h * np.exp(z[3]); x2, y2 = x + w / 2 + z[0] * w - w2 / 2, y + h / 2 + z[1] * h - h2 / 2; a1, b1, a2, b2 = max(0, x2), max(0, y2), min(r['W'], x2 + w2), min(r['H'], y2 + h2); g = max(0, min(x + w, a2) - max(x, a1)) * max(0, min(y + h, b2) - max(y, b1)); return g / (w * h + (a2 - a1) * (b2 - b1) - g)
out['iou'] = [f(z) for z in np.percentile([iou_of(r) for r in T[ND[NEW][1]][['id', 'box', 'W', 'H']].to_dict('records')], [10, 50, 90])]
d, k, _ = ND['new']; out['day_night'] = {}
for t in ('new', NEW):
    d, k, a = ND[t]; g = pd.to_datetime(d.date).dt.hour.to_numpy(); D = OK[a, 'c', 'p40'] - OK[a, 'c', 'p15']; out['day_night'][t] = {n: summary((100 * pd.Series(D[k & s]).groupby(d['loc'].to_numpy()[k & s]).mean()).to_numpy()) for n, s in (('day 6-18h', (g >= 6) & (g < 18)), ('night', (g < 6) | (g >= 18)))}
out['half_b60'] = summary(place(NEW, 'b', (1, 'p60'), (-1, 'p15')))['half']; (O / 'numbers_v8.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
r2 = lambda x: round(x, 3) if isinstance(x, float) else {k: r2(v) for k, v in x.items()} if isinstance(x, dict) else [r2(v) for v in x] if isinstance(x, list) else x
for k, v in out.items(): print(k, r2(v))
