# Run 1, additional: standard errors, comparison of two ways of choosing the width. Reuses the functions of analysis_v4.py.   python analysis_v5.py  ->  numbers_v5.json
import datetime as dt, itertools, json, sys, numpy as np
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; code = (O / 'analysis_v4.py').read_text(encoding='utf-8').split("\n# A. Relative to 15% padding")[0]; exec(compile(code, 'analysis_v4', 'exec')); r5 = {}
S4 = json.loads((O / 'numbers_v4.json').read_text(encoding='utf-8')); AVT = lambda m, v, s: np.array([100 * OK[m, v][(sp == s) & (lo == l)].mean() for l in sorted(set(lo[sp == s]), key=int)])

# Point 1. Relative increase of the error, computed on the mean over locations; confidence interval from resampling locations
r5['std_error'] = {}; g = np.random.default_rng(5)
for m in M:
    r5['std_error'][m] = {}
    for v in ('p25', 'p40', 'p60', 'p100'):
        q = {}; b = {}
        for s in ('cis_test', 'trans_test'):
            a, c = 100 - AVT(m, v, s), 100 - AVT(m, 'p15', s); i = g.integers(len(a), size=(20000, len(a))); q[s] = f(100 * (a.mean() / c.mean() - 1)); b[s] = a[i].mean(1) / c[i].mean(1)
        t = b['trans_test'] / b['cis_test']; r5['std_error'][m][v] = dict(old=q['cis_test'], new=q['trans_test'], quotient=f((1 + q['trans_test'] / 100) / (1 + q['cis_test'] / 100)), kt95=pc(t), p_point=S4['interaction'][m][v]['location'][2])

# Point 2. The actual split by day, and the gap to the nearest training image of the same location
ng = lambda r: dt.date.fromisoformat(r['date'][:10]); tg = lambda r: dt.datetime.fromisoformat(r['date']).timestamp(); H = {}
for r in TR: H.setdefault(str(r['loc']), []).append(tg(r))
H = {k: np.array(z) for k, z in H.items()}; way = np.array([np.abs(H[str(r['loc'])] - tg(r)).min() / 86400 if str(r['loc']) in H else np.nan for r in T]); r5['day_gap'] = {s: dict(med=f(np.median(way[sp == s])), above7=f(100 * (way[sp == s] > 7).mean()), above30=f(100 * (way[sp == s] > 30).mean())) for s in ('cis_val', 'cis_test')}; r5['block_day'] = {}
for l in sorted(H, key=int):
    d = {}; [d.setdefault(ng(r), set()).add('train' if r['split'] in ('train', 'cis_val') else 'test') for r in R if str(r['loc']) == l]; here = ['+'.join(sorted(d[x])) for x in sorted(d)]; block = [(k, len(list(z))) for k, z in itertools.groupby(here)]; clamp = np.mean([(x.toordinal() % 2 == 0) == ('train' in d[x]) for x in d]); r5['block_day'][l] = dict(n_days=len(here), n_blocks=len(block), block_long=max(n for _, n in block), clamp_edge=f(max(clamp, 1 - clamp)), day_of_month=f(max(z := np.mean([(x.day % 2 == 0) == ('train' in d[x]) for x in d]), 1 - z)))

# Point 3. CIS Validation without the 70 overlapping sequences; and the loss at 100% against CIS Test
s0 = {str(r['seq']) for r in TR}; val = (sp == 'cis_val') & ~np.isin(sq, list(s0)); r5['cis_val'] = dict(dup_crops=int(((sp == 'cis_val') & np.isin(sq, list(s0))).sum()), choose={m: max(P, key=lambda v: OK[m, v][val].mean()) for m in M}); c = r5['cis_val']; c['acc_new'] = {m: f(AVT(m, c['choose'][m], 'trans_test').mean()) for m in M}; c['avg'] = f(np.mean(list(c['acc_new'].values())))
def bk(x, k, B=4000): _, i = np.unique(sq[k], return_inverse=True); n = i.max() + 1; W = g.multinomial(n, np.full(n, 1 / n), size=B); return 100 * (W @ np.bincount(i, weights=x[k])) / (W @ np.bincount(i))
c['loss_100'] = {m: dict(val=f(100 * d[val].mean()), test=f(100 * d[sp == 'cis_test'].mean()), diff=f(100 * (d[val].mean() - d[sp == 'cis_test'].mean())), kt95=pc(bk(d, val) - bk(d, sp == 'cis_test'))) for m in M for d in [OK[m, 'p100'] - OK[m, 'p15']]}
c['over_15'] = {m: dict(avg=f(100 * d[val].mean()), kt95=pc(bk(d, val))) for m in M for d in [OK[m, S4['rule']['cis_val']['choose'][m]] - OK[m, 'p15']]}
c['over_15_full'] = {m: dict(avg=f(100 * d[sp == 'cis_val'].mean()), kt95=pc(bk(d, sp == 'cis_val'))) for m in M for d in [OK[m, S4['rule']['cis_val']['choose'][m]] - OK[m, 'p15']]}
# Point 9. Selecting by the mean over locations instead of the pooled number
r5['choose_loc'] = {s: {m: max(P, key=lambda v: AVT(m, v, s).mean()) for m in M} for s in ('cis_val', 'cis_test')}
# Point 7. Margins under 1 point; Point 17. Holm over all 15 comparisons
kt = {(m, v): S4['location'][m]['trans_test'][v]['kt90'][0] for m in M for v in NARROW}; r5['margin'] = {str(b): [sum(z > -b for z in kt.values()), {v: sum(kt[m, v] > -b for m in M) for v in NARROW}] for b in (1, .75, .5)}; r5['holm_common'] = min(holm({(m, v): S4['location'][m]['trans_test'][v]['p'] for m in M for v in WIDTH}).values())
# Point 10. Rare classes (under 300 training crops) at new locations, 100% level
ntr = np.bincount([cl.index(r['cat']) for r in TR], minlength=15); rare = ntr[y] < 300; k = sp == 'trans_test'; r5['rare'] = dict(cls=[CLS[cl[i]] for i in np.flatnonzero(ntr < 300)], n=int((k & rare).sum()), **{m: {t: dict(avg=f(100 * d[k & q].mean()), kt95=pc(bk(d, k & q))) for t, q in (('rare', rare), ('remaining', ~rare))} for m in M for d in [OK[m, 'p100'] - OK[m, 'p15']]})
# Point 14. Side ratio of the box
b = np.array([r['box'][2:] for r in R]); t = b.max(1) / b.min(1); r5['ratio_side'] = {'1.5': f(100 * (t > 1.5).mean()), '2': f(100 * (t > 2).mean())}
(O / 'numbers_v5.json').write_text(json.dumps(r5, ensure_ascii=False, indent=1), encoding='utf-8')
if __name__ == '__main__': [print(k_, json.dumps(v_, ensure_ascii=False, default=str)[:1500]) for k_, v_ in r5.items()]
