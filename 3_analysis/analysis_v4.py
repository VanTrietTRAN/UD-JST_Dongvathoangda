# Run 1, camera location as the unit: differences by width, macro-F1, by animal size, choosing the width by leaving out one location at a time.   python analysis_v4.py  ->  numbers_v4.json
import collections, datetime as dt, itertools, json, sys, numpy as np
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')
O = Path(__file__).resolve().parent; K = (Path(sys.argv[1]) if len(sys.argv) > 1 else O.parent / '2_results' / 'run1') / 'results'; read = lambda t: json.loads((K / t).read_text(encoding='utf-8')); MARGIN = 1.0   # equivalence margin, percentage points
M = 'bsr'; P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; V = P + ['g25', 'b25', 'full']; NARROW, WIDTH = P[:3], P[4:]; CLS = {1: 'opossum', 3: 'raccoon', 5: 'squirrel', 6: 'bobcat', 7: 'skunk', 8: 'dog', 9: 'coyote', 10: 'rabbit', 11: 'bird', 16: 'cat', 21: 'badger', 33: 'car', 34: 'deer', 51: 'fox', 99: 'rodent'}
R = read('ds.json'); TR = [r for r in R if r['split'] == 'train']; T = [r for r in R if r['split'] != 'train']; cl = sorted(CLS); y = np.array([cl.index(r['cat']) for r in T]); sp, sq, lo = [np.array([str(r[k]) for r in T]) for k in ('split', 'seq', 'loc')]
PR = {(m, v): np.load(K / f'pred_{m}_{v}.npy') for m in M for v in V}; OK = {k: (p == y).mean(0) for k, p in PR.items()}; L = {m: read(f'llo_{m}.json') for m in M}; SUBSET = ('cis_val', 'trans_val', 'cis_test', 'trans_test')
rng = np.random.default_rng(0); out = {'margin': MARGIN}; acc = lambda m, v, s: 100 * OK[m, v][sp == s].mean(); f = float
out['acc'] = {m: {v: {s: [f(100 * (PR[m, v][:, sp == s] == y[sp == s]).mean(1).mean()), f(100 * (PR[m, v][:, sp == s] == y[sp == s]).mean(1).std(ddof=1))] for s in SUBSET} for v in V} for m in M}


def holm(p):   # {name: p} -> {name: corrected p}
    cell, c = {}, 0
    for i, k in enumerate(sorted(p, key=p.get)): c = max(c, min(1, (len(p) - i) * p[k])); cell[k] = c
    return cell
def sign_flip(D):   # sign-flipping test over locations: complete enumeration for few locations, sampling for many
    n = len(D); S = np.array(list(itertools.product([1, -1], repeat=n))) if n <= 14 else np.random.default_rng(1).choice([1, -1], size=(200000, n)); p = np.mean(np.abs(S @ D) >= abs(D.sum()) - 1e-9); return f(p if n <= 14 else (p * len(S) + 1) / (len(S) + 1))
def by_loc(d, s): k = sp == s; return np.array([100 * d[k & (lo == l)].mean() for l in sorted(set(lo[k]), key=int)])
def summary(D):
    n, avg, se = len(D), D.mean(), D.std(ddof=1) / len(D) ** .5; a, b = stats.t.ppf([.975, .95], n - 1); return dict(avg=f(avg), kt95=[f(avg - a * se), f(avg + a * se)], kt90=[f(avg - b * se), f(avg + b * se)], p=sign_flip(D), decline=[int((D < 0).sum()), n], equivalence=bool(avg - b * se > -MARGIN and avg + b * se < MARGIN))
def sample(s, g, B=2000): _, i = np.unique(g[sp == s], return_inverse=True); return i, rng.multinomial(i.max() + 1, np.full(i.max() + 1, 1 / (i.max() + 1)), size=B)
BT = {s: sample(s, sq) for s in ('cis_val', 'cis_test', 'trans_test')}
full_image = lambda i, x: np.rint(10 * np.bincount(i, weights=x)).astype(np.int64)   # with ten runs the total number of correct answers is an integer; integer arithmetic gives the same result on every machine
def bs(x, s): i, W = BT[s]; return 10 * (W @ full_image(i, x[sp == s])) / (W @ np.bincount(i))
pc = lambda x, a=95: [f(z) for z in np.percentile(x, [(100 - a) / 2, 50 + a / 2])]

# A. Relative to 15% padding: the location is the unit (one vote per location), the sequence is a secondary check
out['location'] = {}
for m in M:
    out['location'][m] = {}
    for s in ('cis_test', 'trans_test'):
        q = {v: summary(by_loc(OK[m, v] - OK[m, 'p15'], s)) for v in V if v != 'p15'}
        for group in (WIDTH, ['g25', 'b25', 'full']): [q[v].update(p_holm=p) for v, p in holm({v: q[v]['p'] for v in group}).items()]
        for v in q: b = bs(OK[m, v] - OK[m, 'p15'], s); q[v].update(pool=f(acc(m, v, s) - acc(m, 'p15', s)), seq95=pc(b), seq90=pc(b, 90)); q[v]['equivalence_seq'] = q[v]['seq90'][0] > -MARGIN and q[v]['seq90'][1] < MARGIN
        out['location'][m][s] = q
    out['location'][m]['background_gray'] = {s: summary(by_loc(OK[m, 'g25'] - OK[m, 'p25'], s)) for s in ('cis_test', 'trans_test')}; out['location'][m]['blur'] = {s: summary(by_loc(OK[m, 'b25'] - OK[m, 'p25'], s)) for s in ('cis_test', 'trans_test')}

# B. Loss at new locations against known locations: in percentage points and as a ratio of errors
out['interaction'] = {}
for m in M:
    out['interaction'][m] = {}
    for v in WIDTH:
        e = {s: (100 - acc(m, v, s)) / (100 - acc(m, 'p15', s)) for s in ('cis_test', 'trans_test')}; b = {s: (100 - bs(OK[m, v], s), 100 - bs(OK[m, 'p15'], s)) for s in e}; a, c = by_loc(OK[m, v] - OK[m, 'p15'], 'trans_test'), by_loc(OK[m, v] - OK[m, 'p15'], 'cis_test')
        out['interaction'][m][v] = dict(point=f((acc(m, v, 'trans_test') - acc(m, 'p15', 'trans_test')) - (acc(m, v, 'cis_test') - acc(m, 'p15', 'cis_test'))), point95=pc((b['cis_test'][0] - b['cis_test'][1]) - (b['trans_test'][0] - b['trans_test'][1])),
            old_err=f(100 * (e['cis_test'] - 1)), new_err=f(100 * (e['trans_test'] - 1)), quotient=f(e['trans_test'] / e['cis_test']), quotient95=[f(z) for z in np.exp(np.percentile(np.log(b['trans_test'][0] / b['trans_test'][1]) - np.log(b['cis_test'][0] / b['cis_test'][1]), [2.5, 97.5]))], location=[f(a.mean()), f(c.mean()), f(stats.ttest_ind(a, c, equal_var=False).pvalue)])

# C. Why CIS Val selects a wide level
tg = lambda r: dt.datetime.fromisoformat(r['date']).timestamp(); by = collections.defaultdict(list); [by[str(r['loc'])].append(tg(r)) for r in TR]; by = {k: np.array(z) for k, z in by.items()}; day = {(str(r['loc']), r['date'][:10]) for r in TR}; s0 = {str(r['seq']) for r in TR}
near = np.array([np.abs(by[str(r['loc'])] - tg(r)).min() / 3600 if str(r['loc']) in by else np.inf for r in T]); same = np.array([(str(r['loc']), r['date'][:10]) in day for r in T]); dup = np.isin(sq, list(s0)); C = out['cis_val'] = {'same_day': {s: f(100 * same[sp == s].mean()) for s in ('cis_val', 'cis_test')}, 'below_1h': {s: f(100 * (near[sp == s] < 1).mean()) for s in ('cis_val', 'cis_test')}, 'n_seqs': int(len(set(sq[sp == 'cis_val']))), 'seq_dup': int(len(set(sq[sp == 'cis_val']) & s0)), 'choose': {}}
def choice_count(X): c = collections.Counter(X.argmax(0).tolist()); return {P[k]: f(100 * n / X.shape[1]) for k, n in sorted(c.items())}
for m in M:
    i, W = BT['cis_val']; k = sp == 'cis_test'; _, j = np.unique(sq[k], return_inverse=True); n = C['n_seqs']; U = np.zeros((2000, j.max() + 1), np.int64); r2 = np.random.default_rng(1)
    for z in U: z[r2.choice(j.max() + 1, n, replace=False)] = 1
    rest = np.stack([(U @ full_image(j, OK[m, v][k])) / (U @ np.bincount(j)) for v in P]); g = (sp == 'cis_val') & ~dup; width_ = lambda d: f(sum(z for q, z in d.items() if q in ('p40', 'p60', 'p100'))); a, b = choice_count(np.stack([bs(OK[m, v], 'cis_val') for v in P])), choice_count(rest)
    C['choose'][m] = dict(cis_val=max(P, key=lambda v: acc(m, v, 'cis_val')), dedup=max(P, key=lambda v: OK[m, v][g].mean()), fix_cis_test=max(P, key=lambda v: acc(m, v, 'cis_test')), bench_loc=max(P, key=lambda v: np.mean([np.mean(z) for z in L[m][v].values()])), resample_cis_val=a, resample_cis_test=b, width_cis_val=width_(a), width_cis_test=width_(b))
out['rule'] = {t: dict(choose={m: C['choose'][m][t] if t != 'fixed' else 'p15' for m in M}, acc={m: f(acc(m, C['choose'][m][t] if t != 'fixed' else 'p15', 'trans_test')) for m in M}) for t in ('bench_loc', 'cis_val', 'fix_cis_test', 'fixed')}; [q.update(avg=f(np.mean(list(q['acc'].values())))) for q in out['rule'].values()]

# D. Macro-F1 by width (classes with at least 20 crops in the set) and number of species that lose
def f1(p, t, c_): return 100 * np.mean([2 * ((p == c) & (t == c)).sum() / max(1, (p == c).sum() + (t == c).sum()) for c in c_])
out['f1'], out['species'] = {}, {}
for s in ('cis_test', 'trans_test', 'cis_val', 'trans_val'):
    k = sp == s; c_ = [c for c in range(15) if (y[k] == c).sum() >= 20]; out['f1'][s] = dict(n_classes=len(c_), **{m: {v: [f(np.mean(q := [f1(p, y[k], c_) for p in PR[m, v][:, k]])), f(np.std(q, ddof=1))] for v in V} for m in M}); out['species'][s] = {m: {v: {CLS[cl[c]]: f(100 * (OK[m, v] - OK[m, 'p15'])[k & (y == c)].mean()) for c in c_} for v in ('p40', 'p100')} for m in M}

# E. By box size: long side in px on 1,024 px images. Boxes <= 74 px: the window at α = 1 does not exceed 224 px and is not shrunk
B = np.array([r['box'] for r in T]); s_ = 1024 / np.array([max(r['W'], r['H']) for r in T]); w, h = B[:, 2] * s_, B[:, 3] * s_; mx = np.maximum(w, h); group = {'<=74': mx <= 224 / 3, '74-150': (mx > 224 / 3) & (mx <= 150), '150-300': (mx > 150) & (mx <= 300), '>300': mx > 300}; W_, H_ = [np.array([r[z] for r in T]) for z in 'WH']
extra = lambda a: B[:, 2] * B[:, 3] / ((np.minimum(W_, B[:, 0] + (1 + a) * B[:, 2]) - np.maximum(0, B[:, 0] - a * B[:, 2])) * (np.minimum(H_, B[:, 1] + (1 + a) * B[:, 3]) - np.maximum(0, B[:, 1] - a * B[:, 3])))
def cc(d, k): _, i = np.unique(sq[k], return_inverse=True); n = np.bincount(i); z = np.bincount(i, weights=d[k]); u = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), size=2000); return pc(100 * (u @ z) / (u @ n))
out['box_size'] = dict(width=f(np.median(w)), high=f(np.median(h)), area_share={str(a): f(100 * np.median(extra(a))) for a in (0, .15, .25, .4, .6, 1)}, group={s: {m: {t: dict(n=int((q & (sp == s)).sum()), acc15=f(100 * OK[m, 'p15'][q & (sp == s)].mean()), p100=f(100 * (OK[m, 'p100'] - OK[m, 'p15'])[q & (sp == s)].mean()), ci=cc(OK[m, 'p100'] - OK[m, 'p15'], q & (sp == s))) for t, q in group.items()} for m in M} for s in ('cis_test', 'trans_test')})
def side(a): return np.maximum((np.minimum(W_, B[:, 0] + (1 + a) * B[:, 2]) - np.maximum(0, B[:, 0] - a * B[:, 2])), (np.minimum(H_, B[:, 1] + (1 + a) * B[:, 3]) - np.maximum(0, B[:, 1] - a * B[:, 3]))) * s_
out['box_size']['above_224'] = {str(a): f(100 * (side(a) > 224).mean()) for a in (0, .15, .25, .4, .6, 1)}; small = group['<=74'] & (sp == 'trans_test'); assert (side(1)[group['<=74']] <= 224.01).all()

# F. Accuracy with equal weight per location; compares the selection rules on the same measure
out['acc_place'] = {m: {v: {s: f(np.mean([100 * OK[m, v][(sp == s) & (lo == l)].mean() for l in set(lo[sp == s])])) for s in ('cis_test', 'trans_test')} for v in V} for m in M}
for q in out['rule'].values(): q['acc_place'] = {m: out['acc_place'][m][q['choose'][m]]['trans_test'] for m in M}; q['avg_place'] = f(np.mean(list(q['acc_place'].values())))
c = out['rule']; out['llo_n_cis_val'] = {m: summary(by_loc(OK[m, c['bench_loc']['choose'][m]] - OK[m, c['cis_val']['choose'][m]], 'trans_test')) for m in M}; out['llo_n_fixed'] = {m: summary(by_loc(OK[m, c['bench_loc']['choose'][m]] - OK[m, 'p15'], 'trans_test')) for m in M}
(O / 'numbers_v4.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')

if __name__ == '__main__':
    fm = lambda c: '[%+.2f;%+.2f]' % tuple(c); print('A. Relative to 15%, equal weight per location')
    for m in M:
        for s in ('trans_test', 'cis_test'):
            for v in V:
                if v != 'p15': q = out['location'][m][s][v]; print('  ', m, s, f'{v:5}', '%+.2f %s p %.4f%s lower %d/%d %s| pooled %+.2f sequences %s %s' % (q['avg'], fm(q['kt95']), q['p'], ' Holm %.3f' % q['p_holm'] if 'p_holm' in q else '', *q['decline'], 'EQ ' if q['equivalence'] else '', q['pool'], fm(q['seq95']), 'EQ' if q['equivalence_seq'] else ''))
        print('   ', m, 'gray minus real background', {s: '%+.2f %s p %.3f' % (q['avg'], fm(q['kt95']), q['p']) for s, q in out['location'][m]['background_gray'].items()})
    print('B. interaction'); [print('  ', m, v, '%+.2f %s | error known %+.0f%% new %+.0f%% ratio %.2f %s | by location new %+.2f known %+.2f p %.3f' % (q['point'], fm(q['point95']), q['old_err'], q['new_err'], q['quotient'], '[%.2f;%.2f]' % tuple(q['quotient95']), *q['location'])) for m in M for v, q in out['interaction'][m].items()]
    print('C.', json.dumps({k: v for k, v in C.items() if k != 'choose'}, ensure_ascii=False)); [print('  ', m, {k: (round(v) if isinstance(v, float) else v) for k, v in C['choose'][m].items() if 'resample' not in k}) for m in M]; print('  ', {k: (q['choose'], round(q['avg'], 2)) for k, q in out['rule'].items()})
    print('F.', {k: ({m: round(z, 2) for m, z in q['acc_place'].items()}, round(q['avg_place'], 2)) for k, q in out['rule'].items()}); [print('   ', t, m, '%+.2f %s p %.3f' % (q['avg'], fm(q['kt95']), q['p'])) for t in ('llo_n_cis_val', 'llo_n_fixed') for m, q in out[t].items()]; print('   above 224 px', out['box_size']['above_224'])
    print('D.', {m: {v: '%.1f' % out['f1']['trans_test'][m][v][0] for v in V} for m in M}); print('   species that lose at 1.00:', {m: sum(z < 0 for z in out['species']['trans_test'][m]['p100'].values()) for m in M}, '/', out['f1']['trans_test']['n_classes']); print('E.', out['box_size']['width'], out['box_size']['high'], out['box_size']['area_share'], {m: {t: '%d: %+.1f %s' % (q['n'], q['p100'], fm(q['ci'])) for t, q in out['box_size']['group']['trans_test'][m].items()} for m in M})
