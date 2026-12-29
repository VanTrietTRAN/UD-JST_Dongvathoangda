# Run 1: accuracy of three frozen networks on CCT20, nine widths.   python paper_numbers.py  ->  paper_numbers.json
import json, sys, collections, numpy as np
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')
RIGHT_HERE = Path(__file__).resolve().parent; K = (Path(sys.argv[1]) if len(sys.argv) > 1 else RIGHT_HERE.parent / '2_results' / 'run1') / 'results'; B = 2000
NET = 'bsr'; P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; V = P + ['g25', 'b25', 'full']; SUBSET = ('cis_val', 'trans_val', 'cis_test', 'trans_test')
CLS = {1: 'opossum', 3: 'raccoon', 5: 'squirrel', 6: 'bobcat', 7: 'skunk', 8: 'dog', 9: 'coyote', 10: 'rabbit', 11: 'bird', 16: 'cat', 21: 'badger', 33: 'car', 34: 'deer', 51: 'fox', 99: 'rodent'}   # class codes of Caltech Camera Traps
read = lambda t: json.loads((K / t).read_text(encoding='utf-8'))
ds = read('ds.json'); cl = sorted({r['cat'] for r in ds}); assert set(cl) == set(CLS); te = [r for r in ds if r['split'] != 'train']
y = np.array([cl.index(r['cat']) for r in te]); sp, lo, sq, im = [np.array([str(r[k]) for r in te]) for k in ('split', 'loc', 'seq', 'img')]; hour = np.array([int(r['date'][11:13]) for r in te]); night = (hour >= 19) | (hour < 6)
PR = {(m, v): np.load(K / f'pred_{m}_{v}.npy') for m in NET for v in V}; OK = {k: p == y for k, p in PR.items()}; TK = {m: read(f'tk_{m}.json') for m in NET}; LLO = {m: read(f'llo_{m}.json') for m in NET}
out = {}

# 1. Data
out['data'] = {s: dict(crop=len(R), box=len({r['img'] for r in R}), seq=len({r['seq'] for r in R}), location=len({r['loc'] for r in R}), cls={CLS[c]: n for c, n in collections.Counter(r['cat'] for r in R).most_common()})
                 for s in ('train',) + SUBSET for R in [[r for r in ds if r['split'] == s]]}
tr = [r for r in ds if r['split'] == 'train']; s0 = {r['seq'] for r in tr}; out['seq_shared_with_train'] = {s: int(len(set(sq[sp == s]) & s0)) for s in SUBSET}
out['classes_one_train_loc'] = {CLS[c]: [next(iter(L)), sum(r['cat'] == c for r in tr)] for c in cl if len(L := {r['loc'] for r in tr if r['cat'] == c}) == 1}
def extra(r, a):   # share of the frame area covered by the crop window
    x, y_, w, h = r['box']; return max(0, min(r['W'], x + w + a * w) - max(0, x - a * w)) * max(0, min(r['H'], y_ + h + a * h) - max(0, y_ - a * h)) / (r['W'] * r['H'])
A = {a: np.array([extra(r, a) for r in ds]) for a in (0, .15, 1)}; out['area'] = {str(a): dict(med=100 * float(np.median(z)), whole_box=100 * float((z > .99).mean())) for a, z in A.items()}
n_im = collections.Counter(r['img'] for r in ds); out['crops_in_boxes_with_several'] = 100 * sum(n for n in n_im.values() if n > 1) / len(ds)

# 2. Accuracy, macro-F1 (only classes with at least 20 crops in the set)
def f1(p, t, C): return 100 * np.mean([2 * ((p == c) & (t == c)).sum() / max(1, (p == c).sum() + (t == c).sum()) for c in C])
out['acc'] = {m: {v: {s: [100 * OK[m, v][:, sp == s].mean(1).mean(), 100 * OK[m, v][:, sp == s].mean(1).std(ddof=1)] for s in SUBSET} for v in V} for m in NET}; out['f1'] = {}
for s in SUBSET:
    k = sp == s; C = [c for c in range(len(cl)) if (y[k] == c).sum() >= 20]; out['f1'][s] = dict(n_classes=len(C), **{m: float(np.mean([f1(p, y[k], C) for p in PR[m, 'p15'][:, k]])) / 100 for m in NET})

# 3. Cluster bootstrap, the same samples for all comparisons on a set
def cluster(t, g):
    _, i = np.unique(g[sp == t], return_inverse=True); r = np.random.default_rng(0); n = np.bincount(i)
    return i, np.concatenate([r.multinomial(len(n), np.full(len(n), 1 / len(n)), size=200) for _ in range(B // 200)])
CLUSTER = {(t, k): cluster(t, g) for t in ('cis_test', 'trans_test') for k, g in (('seq', sq), ('location', lo))}
def bs(start, sample, t, k): i, W = CLUSTER[t, k]; full_image = lambda x: np.rint(np.bincount(i, weights=x)).astype(np.int64); return 10 * (W @ full_image(10 * start)) / (W @ full_image(sample))   # with ten runs 10 * num is an integer; integer arithmetic gives the same result on every machine
def ci(x): return [float(z) for z in np.percentile(x, [2.5, 97.5])]
def num(m, a, b, t):
    k = sp == t; d = OK[m, a][:, k].mean(0) - OK[m, b][:, k].mean(0); x = bs(d, np.ones(k.sum()), t, 'seq'); L = [d[lo[k] == l].mean() for l in np.unique(lo[k])]
    return dict(d=100 * float(d.mean()), seq=ci(x), location=ci(bs(d, np.ones(k.sum()), t, 'location')), p_seq=float(max(2 * min((x <= 0).mean(), (x >= 0).mean()), 1 / B)), p_seed=float(stats.ttest_rel(OK[m, a][:, k].mean(1), OK[m, b][:, k].mean(1)).pvalue), pos=[int(sum(z > 0 for z in L)), len(L)])
def holm(D):
    for k in ('p_seq', 'p_seed'):
        c = 0
        for i, n in enumerate(sorted(D, key=lambda n: D[n][k])): c = max(c, min(1, (len(D) - i) * D[n][k])); D[n][k + '_holm'] = c
    return D
out['n_p15'] = {m: {t: {v: dict(d=z['d'], seq=z['seq'][:2], box=z['frame'][:2], p_seq=z['p_seq_holm'], p_seed=z['p_run_holm'], leaky=z['p_seq_holm'] < .05 and z['p_run_holm'] < .05) for v, z in TK[m]['diff'][t].items()} for t in ('cis_test', 'trans_test')} for m in NET}
out['n_p15_loc'] = {m: {v: num(m, v, 'p15', 'trans_test') for v in V if v != 'p15'} for m in NET}
out['background'] = {m: holm({f'{v}_{t}': num(m, v, 'p25', t) for v in ('g25', 'b25') for t in ('cis_test', 'trans_test')}) for m in NET}   # Holm over the 4 comparisons of every network

# 4. Choosing the width
out['llo'] = {m: {v: TK[m]['sel'][v]['site'] for v in P} for m in NET}; out['choose'] = {m: TK[m]['chosen'] for m in NET}; out['choose_cis_val'] = {m: {t: num(m, out['choose'][m]['site'], out['choose'][m]['cis_val'], t) for t in ('cis_test', 'trans_test')} for m in NET}
r = np.random.default_rng(7); out['choice_repeats'] = {}
for m in NET:
    X = np.array([[100 * np.mean(z) for z in LLO[m][v].values()] for v in P]); w = r.multinomial(X.shape[1], np.full(X.shape[1], 1 / X.shape[1]), size=10000); out['choice_repeats'][m] = {P[k]: n / 100 for k, n in collections.Counter((X @ w.T).argmax(0)).most_common()}
out['llo_loc_120'] = {m: [min(q := [100 * float(np.mean(LLO[m][v]['120'])) for v in P]), max(q)] for m in NET}

# 5. Night images (19:00 to before 06:00), 15% padding: night error minus day error
out['night'] = {t: dict(ratio=100 * float(night[sp == t].mean())) for t in ('cis_test', 'trans_test')}
for t in out['night']:
    k = sp == t; N = night[k].astype(float)
    for m in NET: e = 1 - OK[m, 'p15'][:, k].mean(0); out['night'][t][m] = dict(night=100 * float(e[N == 1].mean()), day=100 * float(e[N == 0].mean()), gap=100 * float(e[N == 1].mean() - e[N == 0].mean()), seq=ci(bs(e * N, N, t, 'seq') - bs(e * (1 - N), 1 - N, t, 'seq')), location=ci(bs(e * N, N, t, 'location') - bs(e * (1 - N), 1 - N, t, 'location')))
(RIGHT_HERE / 'numbers_paper.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
if __name__ == '__main__':
    for k in ('data', 'seq_shared_with_train', 'classes_one_train_loc', 'area', 'crops_in_boxes_with_several', 'f1', 'background', 'choose_cis_val', 'choice_repeats', 'llo_loc_120', 'night'): print(k, json.dumps(out[k], ensure_ascii=False, default=float))
