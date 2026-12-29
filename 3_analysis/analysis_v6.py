# Run 2 (53 new locations, separating the causes, validation set, learning rate), recomputed from the raw predictions and compared with tk2_*.json of the notebook.   python analysis_v6.py  ->  numbers_v6.json
import hashlib, itertools, json, sys, tempfile, zipfile, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; TMP = tempfile.TemporaryDirectory(); zipfile.ZipFile(O.parent / '2_results' / 'DG11_run2.zip').extractall(TMP.name); K = Path(TMP.name) / 'results';   # unpacked to a temporary folder that is deleted at the end
def read_npz(t):   # read and close the file, so that Windows can delete the temporary folder
    with np.load(K / t) as z: return {k: z[k] for k in z.files}
read = lambda t: json.loads((K / t).read_text(encoding='utf-8')); M = 'bsr'; P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; NARROW, WIDTH = P[:3], P[4:]; f = float
R, Q, N = [pd.DataFrame(read(t)) for t in ('ds.json', 'ds_new.json', 'ds_bridge.json')]; CL = sorted(R['cat'].unique()); code = lambda d: d['cat'].map({c: i for i, c in enumerate(CL)}).to_numpy(); T = R[R.split != 'train'].reset_index(drop=True); TR = R[R.split == 'train'].reset_index(drop=True); out = {}
assert hashlib.sha256(json.dumps(read('ds_new.json'), sort_keys=True, separators=(',', ':')).encode()).hexdigest() == '7004a93f07efc3cc51e550ba54655e04ef26c4e77f871430c30c98d752d842c1', 'the list differs from the fixed version'
OK = {('new', m, v[0].stem.split('_')[2]): (np.load(v[0]) == code(Q)).mean(0) for m in M for v in [(p,) for p in K.glob(f'new_{m}_*.npy')]} | {('old', m, p.stem.split('_')[2]): (np.load(p) == code(T)).mean(0) for m in M for p in K.glob(f'pred2_{m}_*.npy')}
g53 = Q.groupby('loc').id.transform('size') >= 20; GROUP = {'new': (Q, g53.to_numpy()), 'trans_test': (T, (T.split == 'trans_test').to_numpy()), 'cis_test': (T, (T.split == 'cis_test').to_numpy())}; bench = lambda t: 'new' if t == 'new' else 'old'
def place(t, m, *pairs):   # signed sum of crop styles, mean within every location
    d, k = GROUP[t]; x = sum(s * OK[bench(t), m, v] for s, v in pairs); return 100 * pd.Series(x[k]).groupby(d['loc'][k].to_numpy()).mean().to_numpy()
HEAD = {}   # one table of signs shared by all tests with the same number of locations
def summary(D):
    n = len(D); lo95, hi95 = stats.t.interval(.95, n - 1, D.mean(), stats.sem(D)); lo90, hi90 = stats.t.interval(.90, n - 1, D.mean(), stats.sem(D))
    if n <= 14: p = np.mean([abs(np.dot(s, D)) >= abs(D.sum()) - 1e-9 for s in itertools.product((1, -1), repeat=n)])
    else:
        if n not in HEAD: HEAD[n] = np.random.default_rng(11).integers(0, 2, size=(200000, n)).astype(np.float64) * 2 - 1
        S = HEAD[n]; p = (np.count_nonzero(np.abs(S @ D) >= abs(D.sum()) - 1e-9) + 1) / 200001
    return dict(avg=f(D.mean()), kt95=[f(lo95), f(hi95)], kt90=[f(lo90), f(hi90)], p=f(p), decline=[int((D < -1e-9).sum()), n])
def holm(p): cell = sorted(p, key=p.get); c = 0; r = {}; [r.__setitem__(k, f(c := max(c, min(1, (len(cell) - i) * p[k])))) for i, k in enumerate(cell)]; return r
DRAWS = {}   # resamples of the sequences, shared when the number of sequences is the same
def boot(d, k, x, B=4000):
    u, i = np.unique(d['seq'][k], return_inverse=True); n = np.bincount(i); z = np.bincount(i, weights=x[k])
    if len(u) not in DRAWS: DRAWS[len(u)] = np.random.default_rng(3).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(np.float64)
    W = DRAWS[len(u)]; return [f(q) for q in np.percentile(100 * (W @ z) / (W @ n), [2.5, 97.5])]

# 1. Hypotheses written in advance
out['new'] = {'n_loc': int(Q['loc'][g53].nunique()), 'crop': int(g53.sum())}
for m in M:
    q = {v: summary(place('new', m, (1, v), (-1, 'p15'))) for v in P if v != 'p15'}; [q[v].update(p_holm=p) for v, p in holm({v: q[v]['p'] for v in WIDTH}).items()]
    for v in q: x = OK['new', m, v] - OK['new', m, 'p15']; q[v].update(pool=f(100 * x.mean()), seq95=boot(Q, np.ones(len(Q), bool), x))
    c = {v: summary(place('new', m, (1, v), (-1, 'p15'))) for v in ('g25', 'b25', 'full')}; [c[v].update(p_holm=p) for v, p in holm({v: c[v]['p'] for v in c}).items()]
    for v in NARROW: a, b = q[v]['kt90']; q[v]['read'] = 'ok' if a > -1 else 'reject' if b < -1 else 'not_enough'
    out['new'][m] = dict(n_p15=q, control=c, acc={v: f(place('new', m, (1, v)).mean()) for v in P}, H1={v: q[v]['avg'] < 0 and q[v]['p_holm'] < .05 for v in ('p40', 'p100')}, H2={v: q[v]['read'] for v in NARROW}, acc_pool={v: f(100 * OK['new', m, v].mean()) for v in P})
y53, k53 = code(Q), g53.to_numpy(); H = np.load(K / 'new_b_p15.npy')[:, k53]; yy = y53[k53]; c20 = [c for c in range(len(CL)) if (yy == c).sum() >= 20]; ac = 100 * (H == yy).mean(1)
F1 = lambda p: np.mean([2 * ((p == c) & (yy == c)).sum() / ((p == c).sum() + (yy == c).sum()) for c in c20])
out['table1'] = dict(location=int(Q['loc'][g53].nunique()), crop=int(k53.sum()), image=int(Q.img[g53].nunique()), seq=int(Q.seq[g53].nunique()), acc=f(ac.mean()), sd=f(ac.std(ddof=1)), f1=f(np.mean([F1(p) for p in H])), n_classes=len(c20))
# 2. Separating the causes
out['split_parts'] = {t: {m: {a: dict(total=summary(place(t, m, (1, 'p' + a), (-1, 'p15'))), detail=summary(place(t, m, (1, 'd' + a), (-1, 'p15'))), small_size=summary(place(t, m, (1, 'k' + a), (-1, 'd' + a))), background=summary(place(t, m, (1, 'p' + a), (-1, 'k' + a)))) for a in ('40', '60', '100')} for m in M} for t in GROUP}
# 3. Three ways of holding out validation images within the training set
out['held_out'] = {}
for m in M:
    Z = read_npz(f'inside_{m}.npz'); D = {c: Z[c][:, :, 0, 0].astype(float).mean(1) for c in ('same_day', 'other_day', 'other_loc')}; A = np.ones(len(TR), bool); l = TR['loc'].to_numpy(); s = lambda x: 100 * pd.Series(x).groupby(l).mean().to_numpy(); out['held_out'][m] = {}
    for c, x in D.items(): e = 1 - x.mean(1); out['held_out'][m][c] = dict(choose=P[int(x.mean(1).argmax())], acc15=f(100 * x[3].mean()), loss100=f(100 * (x[8] - x[3]).mean()), kt95=boot(TR, A, x[8] - x[3]), loss100_place=summary(s(x[8] - x[3])), err_rise=f(100 * (e[8] / e[3] - 1)))
    for a, b in (('other_loc', 'same_day'), ('other_day', 'same_day'), ('other_loc', 'other_day')):
        x = (D[a][8] - D[a][3]) - (D[b][8] - D[b][3]); out['held_out'][m][f'{a}-{b}'] = dict(pool=f(100 * x.mean()), kt95=boot(TR, A, x), place=summary(s(x)))
t = pd.to_datetime(TR.date).astype('int64').to_numpy() / 1e9 / 86400 if pd.to_datetime(TR.date).dtype == 'datetime64[ns]' else pd.to_datetime(TR.date).to_numpy().astype('datetime64[s]').astype(float) / 86400; ph = read_npz('inside_b.npz'); l = TR['loc'].to_numpy()
def way(parts): d = np.full(len(TR), np.nan); [d.__setitem__(i, np.min(np.abs(t[(l == l[i]) & (parts != parts[i])] - t[i]))) for i in range(0, len(TR), 5)]; return d
out['held_out']['day_gap'] = {c: dict(med=f(np.nanmedian(d := way(ph[c + '_parts']))), above7=f(100 * np.nanmean(d[~np.isnan(d)] > 7))) for c in ('same_day', 'other_day')}
# 4. Bridging
key = {(a, b): i for i, (a, b) in enumerate(zip(T.split, T.id))}; J = np.array([key[a, b] for a, b in zip(N.split, N.id)]); yn = code(N); out['bridge'] = {'n': len(N)}
for m in M:
    a, b = {v: (np.load(K / f'bridge_{m}_{v}.npy') == yn).mean(0) for v in P}, {v: OK['old', m, v][J] for v in P}; A = np.ones(len(N), bool); out['bridge'][m] = dict(start=f(100 * a['p15'].mean()), main=f(100 * b['p15'].mean()), shift=f(100 * (a['p15'] - b['p15']).mean()), kt95=boot(N, A, a['p15'] - b['p15']), widths={v: dict(start=f(100 * (a[v] - a['p15']).mean()), main=f(100 * (b[v] - b['p15']).mean()), diff95=boot(N, A, (a[v] - a['p15']) - (b[v] - b['p15']))) for v in ('p0', 'p10', 'p40', 'p100')})
# 5. Sensitivity: 8 configurations (epochs x learning rate), and the selection rule at the 53 locations
out['sensitivity'] = {}; nc = len(T)
for m in M:
    G = {v: np.load(K / f'lrsearch_{m}_{v}.npy').astype(float) / 10 for v in P}; h = lambda e, r, v: 100 * pd.Series((G[v][e, r, nc:] - G['p15'][e, r, nc:])[g53.to_numpy()]).groupby(Q['loc'][g53].to_numpy()).mean().mean(); k = GROUP['trans_test'][1]; h9 = lambda e, r, v: 100 * pd.Series((G[v][e, r, :nc] - G['p15'][e, r, :nc])[k]).groupby(T['loc'][k].to_numpy()).mean().mean()
    out['sensitivity'][m] = {v: {t: [f(min(z)), f(max(z))] for t, H in (('new', h), ('trans_test', h9)) for z in [[H(e, r, v) for e in (0, 1) for r in range(4)]]} for v in ('p0', 'p10', 'p40', 'p100')}
L = {m: json.loads((O.parent / '2_results' / 'run1' / 'results' / f'llo_{m}.json').read_text()) for m in M}; A9 = lambda m, v, s: OK['old', m, v][(T.split == s).to_numpy()].mean(); law = dict(bench_loc=lambda m: max(P, key=lambda v: np.mean([np.mean(z) for z in L[m][v].values()])), cis_val=lambda m: max(P, key=lambda v: A9(m, v, 'cis_val')), trans_val=lambda m: max(P, key=lambda v: A9(m, v, 'trans_val')), fixed=lambda m: 'p15', cis_test=lambda m: max(P, key=lambda v: A9(m, v, 'cis_test')))
out['rule'] = {k: dict(choose={m: h(m) for m in M}, nine={m: f(place('trans_test', m, (1, h(m))).mean()) for m in M}, new={m: f(place('new', m, (1, h(m))).mean()) for m in M}) for k, h in law.items()}; [q.update(mean_nine=f(np.mean(list(q['nine'].values()))), mean_new=f(np.mean(list(q['new'].values())))) for q in out['rule'].values()]
# 6. Why the 53 locations differ from the 9 locations: species, box size, year
def describe(d): b = np.array(d.box.tolist()); s = 1024 / np.maximum(d.W, d.H).clip(lower=1024); return dict(long_side=f(np.median(b[:, 2:].max(1) * s)), species={str(k): f(100 * v) for k, v in d['cat'].value_counts(normalize=True).head(5).items()}, year={k: f(100 * v) for k, v in d.date.str[:4].value_counts(normalize=True).head(3).items()})
out['describe'] = {t: describe(d[k]) for t, (d, k) in GROUP.items()}; out['species_40'] = {t: {m: {str(c): [int(n), f(x)] for c in CL for sel in [k & (d['cat'] == c).to_numpy()] for n in [sel.sum()] if n >= 20 for x in [100 * (OK[bench(t), m, 'p40'] - OK[bench(t), m, 'p15'])[sel].mean()]} for m in M} for t, (d, k) in GROUP.items() if t != 'cis_test'}
out['gray25'] = {t: {m: summary(place(t, m, (1, 'g25'), (-1, 'p25'))) for m in M} for t in GROUP}
out['two_species'] = {t: f(100 * d['cat'][k].isin([1, 3]).mean()) for t, (d, k) in GROUP.items()}   # raccoon and opossum
# compared with tk2 of the notebook
bad = 0
for m in M:
    tk = read(f'tk2_{m}.json')
    for v, q in out['new'][m]['n_p15'].items(): z = tk['n_p15']['new'][v]; bad = max(bad, abs(z['avg'] - q['avg']), *[abs(a - b) for a, b in zip(z['kt95'] + z['kt90'], q['kt95'] + q['kt90'])], abs(z['pool'] - q['pool'])); assert abs(z['decline'][0] - q['decline'][0]) <= 1 and abs(z['p'] - q['p']) < .004, (m, v, z['p'], q['p'])
    for t in GROUP:
        for a in ('40', '60', '100'): bad = max(bad, *[abs(tk['split_parts'][t][a][k]['avg'] - out['split_parts'][t][m][a][k]['avg']) for k in ('total', 'detail', 'small_size', 'background')])
    for c in ('same_day', 'other_day', 'other_loc'): z = tk['held_out'][c]; assert z['choose'] == out['held_out'][m][c]['choose']; bad = max(bad, abs(z['pool']['p100'] - z['pool']['p15'] - out['held_out'][m][c]['loss100']))
out['diff_from_notebook'] = f(bad); (O / 'numbers_v6.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
if __name__ == '__main__':
    F = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['avg'], *q['kt95']); print('largest deviation from the notebook %.1e' % bad); [print(m, v, F(q), 'p Holm %.4f' % q['p_holm'] if 'p_holm' in q else 'k90 [%+.2f; %+.2f] %s' % (*q['kt90'], q['read'])) for m in M for v, q in out['new'][m]['n_p15'].items()]
    for m in M: z = out['held_out'][m]; print(m, {c: (z[c]['choose'], round(z[c]['acc15'], 1), round(z[c]['loss100'], 2), [round(x, 2) for x in z[c]['kt95']], 'error +%.0f%%' % z[c]['err_rise'], F(z[c]['loss100_place'])) for c in ('same_day', 'other_day', 'other_loc')}, '\n   ', {k: (round(q['pool'], 2), [round(x, 2) for x in q['kt95']], F(q['place']), round(q['place']['p'], 4)) for k, q in z.items() if '-' in k})
    print(out['held_out']['day_gap']); [print('bridge', m, {k: (round(z, 2) if not isinstance(z, (list, dict)) else z) for k, z in out['bridge'][m].items() if k != 'widths'}, {v: [round(x, 2) for x in (q['start'], q['main'], *q['diff95'])] for v, q in out['bridge'][m]['widths'].items()}) for m in M]
    print('sensitivity', {m: {v: {t: [round(x, 2) for x in z] for t, z in q.items()} for v, q in out['sensitivity'][m].items()} for m in M}); [print(k, q['choose'], {t: {m: round(x, 2) for m, x in q[t].items()} for t in ('nine', 'new')}, round(q['mean_nine'], 2), round(q['mean_new'], 2)) for k, q in out['rule'].items()]; print(out['describe']); print({t: {m: {c: (n, round(x, 1)) for c, (n, x) in q.items()} for m, q in z.items()} for t, z in out['species_40'].items()})
