# Run 3 (BioCLIP 2) and run 4 (shifted boxes, gap in days), recomputed from the raw predictions and compared with tk2_c.json and tk4_*.json of the notebooks.   python analysis_v7.py  ->  numbers_v7.json
import hashlib, io, itertools, json, sys, zipfile, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; ZP = {k: zipfile.ZipFile(O.parent / '2_results' / f'DG11_run{k}.zip') for k in (2, 3, 4)}; f = float
raw = lambda k, t: ZP[k].read('results/' + t); read = lambda k, t: json.loads(raw(k, t)); npy = lambda k, t: np.load(io.BytesIO(raw(k, t)))
def npz(k, t):
    with np.load(io.BytesIO(raw(k, t))) as z: return {a: z[a] for a in z.files}
P = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; NARROW, WIDTH = P[:3], P[4:]; M3, M4 = 'bsr', 'bsrc'; RUN = dict(b=2, s=2, r=2, c=3)
R, Q = pd.DataFrame(read(3, 'ds.json')), pd.DataFrame(read(3, 'ds_new.json')); assert raw(3, 'ds_new.json') == raw(2, 'ds_new.json') or read(3, 'ds_new.json') == read(2, 'ds_new.json'); assert read(3, 'ds.json') == read(4, 'ds.json') == read(2, 'ds.json')
CL = sorted(R['cat'].unique()); code = lambda d: d['cat'].map({c: i for i, c in enumerate(CL)}).to_numpy(); T, TR = [R[k].reset_index(drop=True) for k in (R.split != 'train', R.split == 'train')]; yT, yQ = code(T), code(Q)
g53 = (Q.groupby('loc').id.transform('size') >= 20).to_numpy(); GROUP = {'new': (Q, g53), 'trans_test': (T, (T.split == 'trans_test').to_numpy()), 'cis_test': (T, (T.split == 'cis_test').to_numpy())}
CUT = P + [a + b for a in 'kd' for b in ('40', '60', '100')]; OK = {}
for m in M4:
    for v in CUT: OK['new', m, v] = (npy(RUN[m], f'new_{m}_{v}.npy') == yQ).mean(0); OK['old', m, v] = (npy(RUN[m], f'pred2_{m}_{v}.npy') == yT).mean(0)
bench = lambda t: 'new' if t == 'new' else 'old'
def avg_place(x, k, l): return 100 * pd.Series(x[k]).groupby(l[k]).mean().to_numpy()
def place(t, m, *pairs): d, k = GROUP[t]; return avg_place(sum(s * OK[bench(t), m, v] for s, v in pairs), k, d['loc'].to_numpy())
HEAD, DRAWS = {}, {}
def summary(D):
    n = len(D); lo95, hi95 = stats.t.interval(.95, n - 1, D.mean(), stats.sem(D)); lo90, hi90 = stats.t.interval(.90, n - 1, D.mean(), stats.sem(D))
    if n not in HEAD: HEAD[n] = np.array(list(itertools.product((1, -1), repeat=n)), np.float64) if n <= 14 else np.random.default_rng(11).integers(0, 2, size=(200000, n)).astype(np.float64) * 2 - 1
    h = np.abs(HEAD[n] @ D) >= abs(D.sum()) - 1e-6; p = h.mean() if n <= 14 else (h.sum() + 1) / (len(h) + 1); return dict(avg=f(D.mean()), kt95=[f(lo95), f(hi95)], kt90=[f(lo90), f(hi90)], p=f(p), decline=[int((D < -1e-9).sum()), n])
def holm(p):
    cell = sorted(p, key=p.get); c = 0; r = {}
    for i, k in enumerate(cell): c = max(c, min(1, (len(cell) - i) * p[k])); r[k] = f(c)
    return r
def boot(s, x, B=2000):
    u, i = np.unique(s, return_inverse=True); n = np.bincount(i).astype(np.float64); z = np.bincount(i, weights=x).astype(np.float64)
    if len(u) not in DRAWS: DRAWS[len(u)] = np.random.default_rng(3).multinomial(len(u), np.full(len(u), 1 / len(u)), size=B).astype(np.float64)
    W = DRAWS[len(u)]; return [f(q) for q in np.percentile(100 * (W @ z) / (W @ n), [2.5, 97.5])]
out = {}

# 1. BioCLIP 2: width, separating the causes, curve by learning rate
out['bio'] = {'n_loc': int(Q['loc'][g53].nunique())}
for t in GROUP:
    q = {v: summary(place(t, 'c', (1, v), (-1, 'p15'))) for v in P if v != 'p15'}; [q[v].update(p_holm=p) for v, p in holm({v: q[v]['p'] for v in WIDTH}).items()]; d, k = GROUP[t]
    k_ = np.ones(len(d), bool) if t == 'new' else k   # the pooled number uses all 63 locations, as in v6
    for v in q: x = (OK[bench(t), 'c', v] - OK[bench(t), 'c', 'p15'])[k_]; q[v].update(pool=f(100 * x.mean()), seq95=boot(d['seq'].to_numpy()[k_], x))
    for v in NARROW: a, b = q[v]['kt90']; q[v]['read'] = 'ok' if a > -1 else 'reject' if b < -1 else 'not_enough'
    out['bio'][t] = dict(n_p15=q, acc={v: f(place(t, 'c', (1, v)).mean()) for v in P}, acc_pool={v: f(100 * OK[bench(t), 'c', v][k].mean()) for v in P}, split_parts={a: {n: summary(place(t, 'c', *z)) for n, z in dict(total=((1, 'p' + a), (-1, 'p15')), detail=((1, 'd' + a), (-1, 'p15')), small_size=((1, 'k' + a), (-1, 'd' + a)), background=((1, 'p' + a), (-1, 'k' + a))).items()} for a in ('40', '60', '100')})
# difference from the other three networks, paired by location: (gain or loss of BioCLIP 2) − (gain or loss of network m)
out['other_net'] = {t: {m: {v: summary(place(t, 'c', (1, v), (-1, 'p15')) - place(t, m, (1, v), (-1, 'p15'))) for v in ('p40', 'p100')} for m in M3} for t in ('new', 'trans_test')}
G = {v: npy(3, f'lrsearch_c_{v}.npy').astype(float) / 10 for v in P}; nc = len(T); out['sensitivity'] = {v: {t: [f(min(z)), f(max(z))] for t, a, d, k in (('new', slice(nc, None), Q, g53), ('trans_test', slice(0, nc), T, GROUP['trans_test'][1])) for z in [[avg_place(G[v][e, r, a] - G['p15'][e, r, a], k, d['loc'].to_numpy()).mean() for e in (0, 1) for r in range(4)]]} for v in ('p0', 'p10', 'p40', 'p60', 'p100')}
# bridging
N = pd.DataFrame(read(3, 'ds_bridge.json')); key = {(a, b): i for i, (a, b) in enumerate(zip(T.split, T.id))}; J = np.array([key[a, b] for a, b in zip(N.split, N.id)]); a, b = [{v: g(v) for v in ('p0', 'p15', 'p40', 'p100')} for g in (lambda v: (npy(3, f'bridge_c_{v}.npy') == code(N)).mean(0), lambda v: OK['old', 'c', v][J])]
out['bridge'] = dict(shift=f(100 * (a['p15'] - b['p15']).mean()), kt95=boot(N.seq.to_numpy(), a['p15'] - b['p15']), diff={v: dict(pool=f(100 * ((a[v] - a['p15']) - (b[v] - b['p15'])).mean()), kt95=boot(N.seq.to_numpy(), (a[v] - a['p15']) - (b[v] - b['p15']))) for v in ('p0', 'p40', 'p100')})
# by box size, day/night, species (pooled over crops): is the opposite result due to one group of images
def side(d): b = np.array(d.box.tolist()); return b[:, 2:].max(1) * 1024 / np.maximum(d.W, d.H).clip(lower=1024).to_numpy()
out['group'] = {}
for t in ('new', 'trans_test'):
    d, k = GROUP[t]; c = side(d); g = pd.to_datetime(d.date).dt.hour.to_numpy(); q = np.quantile(c[k], [1 / 3, 2 / 3]); S = {'small box': c <= q[0], 'medium box': (c > q[0]) & (c <= q[1]), 'large box': c > q[1], '7-17h': (g >= 7) & (g < 17), '19-5h': (g >= 19) | (g < 5)} | {f'class {z}': (d['cat'] == z).to_numpy() for z in CL}
    out['group'][t] = {n: dict(crop=int((k & s).sum()), **{m: {v: f(100 * (OK[bench(t), m, v] - OK[bench(t), m, 'p15'])[k & s].mean()) for v in ('p40', 'p100')} for m in M4}) for n, s in S.items() if (k & s).sum() >= 100}

# 2. Ways of choosing the width, with BioCLIP 2
l = TR['loc'].to_numpy(); Z = {m: npz(RUN[m], f'inside_{m}.npz') for m in M4}; out['held_out'] = {}
for m in M4:
    r = out['held_out'][m] = {}
    for c in ('same_day', 'other_day', 'other_loc'): x = Z[m][c][:, :, 0, 0].astype(float).mean(1); w = np.array([avg_place(z, np.ones(len(l), bool), l).mean() for z in x]); r[c] = dict(choose=P[int(x.mean(1).argmax())], choose_place=P[int(w.argmax())], n_15={v: f(100 * (x[i] - x[3]).mean()) for i, v in enumerate(P)}, place100=summary(avg_place(x[8] - x[3], np.ones(len(l), bool), l)), place60=summary(avg_place(x[7] - x[3], np.ones(len(l), bool), l)))
LLO = {m: json.loads((O.parent / '2_results' / 'run1' / 'results' / f'llo_{m}.json').read_text()) for m in M3}; llo = lambda m: out['held_out'][m]['other_loc']['choose_place'] if m == 'c' else max(P, key=lambda v: np.mean([np.mean(z) for z in LLO[m][v].values()])); A9 = lambda m, v, s: OK['old', m, v][(T.split == s).to_numpy()].mean()
law = dict(bench_loc=llo, cis_val=lambda m: max(P, key=lambda v: A9(m, v, 'cis_val')), trans_val=lambda m: max(P, key=lambda v: A9(m, v, 'trans_val')), fixed=lambda m: 'p15', cis_test=lambda m: max(P, key=lambda v: A9(m, v, 'cis_test')))
out['rule'] = {k: dict(choose={m: h(m) for m in M4}, nine={m: f(place('trans_test', m, (1, h(m))).mean()) for m in M4}, new={m: f(place('new', m, (1, h(m))).mean()) for m in M4}) for k, h in law.items()}; [q.update(mean_nine=f(np.mean(list(q['nine'].values()))), mean_new=f(np.mean(list(q['new'].values())))) for q in out['rule'].values()]; out['llo_two_way'] = {m: [llo(m), out['held_out'][m]['other_loc']['choose_place']] for m in M3}

# 3. Boxes shifted at random (run 4)
def iou_of(r):   # overlap between the hand-drawn box and the shifted box, same formula as in the notebook
    z = np.clip(np.random.default_rng(int(hashlib.sha1(str(r['id']).encode()).hexdigest()[:15], 16)).normal(size=4), -2.5, 2.5) * .10; x, y, w, h = r['box']; w2, h2 = w * np.exp(z[2]), h * np.exp(z[3]); x2, y2 = x + w / 2 + z[0] * w - w2 / 2, y + h / 2 + z[1] * h - h2 / 2; g = max(0, min(x + w, x2 + w2) - max(x, x2)) * max(0, min(y + h, y2 + h2) - max(y, y2)); return g / (w * h + w2 * h2 - g)
iou = np.array([iou_of(r) for r in T[GROUP['trans_test'][1]][['id', 'box']].to_dict('records')]); out['iou'] = [f(z) for z in np.percentile(iou, [10, 50, 90])]
E = ['e0', 'e10', 'e15', 'e25', 'e40']; TV = P + ['m10']; out['shift'] = {}; lo = T['loc'].to_numpy()
for m in M3:
    orig = npy(4, f'orig_{m}.npy'); assert (orig == npy(4, f'pred_{m}_p15.npy')).all() if f'results/pred_{m}_p15.npy' in ZP[4].namelist() else True; C = npz(4, f'cross_{m}.npz')['right'] / 10; L = npz(4, f'shift_{m}.npz'); out['shift'][m] = {}
    for t in ('trans_test', 'cis_test'):
        k = GROUP[t][1]; r = out['shift'][m][t] = {}
        for c in ('trial_only', 'both'):
            X = {e: L[c][i] / 10 for i, e in enumerate(E)}; s = {e: summary(avg_place(X[e] - X['e15'], k, lo)) for e in E if e != 'e15'}; [s[e].update(p_holm=p) for e, p in holm({e: s[e]['p'] for e in ('e25', 'e40')}).items()]; r[c] = dict(acc={e: f(avg_place(X[e], k, lo).mean()) for e in E}, n_15=s, loss={e: summary(avg_place(X[e] - C[P.index('p' + e[1:]), P.index('p' + e[1:])], k, lo)) for e in E})
        r['cross15'] = {b: summary(avg_place(C[3, j] - C[3, 3], k, lo)) for j, b in enumerate(TV) if b != 'p15'}
# 4. Gap in days (run 4)
out['day'] = {}; sq = TR['seq'].to_numpy(); all_done = np.ones(len(TR), bool); GN = ('adjacent', 'way_1', 'way_7', 'way_14')
for m in M3:
    D = npz(4, f'day_{m}.npz'); blur = read(4, f'day_{m}.json'); X = {c: D[c].astype(float) / 5 for c in GN}; r = out['day'][m] = {}
    for c in GN: r[c] = dict(way=f(np.median(blur[c]['day_gap_med'])), n_images=[min(blur[c]['n_images_learn']), max(blur[c]['n_images_learn'])], cls_loss=blur[c]['cls_loss'], choose=P[int(X[c].mean(1).argmax())], acc15=f(100 * X[c][3].mean()), n_15={v: f(100 * (X[c][i] - X[c][3]).mean()) for i, v in enumerate(P)}, err_rise=f(100 * ((1 - X[c][8].mean()) / (1 - X[c][3].mean()) - 1)))
    r['diff14'] = {v: dict(pool=f(100 * d.mean()), kt95=boot(sq, d), place=summary(avg_place(d, all_done, l))) for i, v in ((6, 'p40'), (7, 'p60'), (8, 'p100')) for d in [(X['adjacent'][i] - X['adjacent'][3]) - (X['way_14'][i] - X['way_14'][3])]}
    r['dup_share'] = all((npz(4, f'day_{z}.npz')['parts'] == D['parts']).all() for z in M3)
# compared with the notebook
bad = 0; tk = read(3, 'tk2_c.json')
for t in GROUP:
    for v, q in out['bio'][t]['n_p15'].items(): z = tk['n_p15'][t][v]; bad = max(bad, abs(z['avg'] - q['avg']), abs(z['pool'] - q['pool']), *[abs(a - b) for a, b in zip(z['kt95'] + z['kt90'], q['kt95'] + q['kt90'])]); assert abs(z['p'] - q['p']) < .004, (t, v, z['p'], q['p'])
    for a in ('40', '60', '100'): bad = max(bad, *[abs(tk['split_parts'][t][a][k]['avg'] - out['bio'][t]['split_parts'][a][k]['avg']) for k in ('total', 'detail', 'small_size', 'background')])
for m in M3:
    tk = read(4, f'tk4_{m}.json')
    for t in ('trans_test', 'cis_test'):
        for c in ('trial_only', 'both'): bad = max(bad, *[abs(a - b) for e, q in out['shift'][m][t][c]['n_15'].items() for z in [tk[t][c]['n_15'][e]] for a, b in zip([z['avg']] + z['kt95'] + z['kt90'], [q['avg']] + q['kt95'] + q['kt90'])], *[abs(tk[t][c]['loss_due_to_shift'][e]['avg'] - out['shift'][m][t][c]['loss'][e]['avg']) for e in E])
    for c in GN: assert tk['day'][c]['choose'] == out['day'][m][c]['choose']; bad = max(bad, *[abs(q['pool'] - out['day'][m][c]['n_15'][v]) for v, q in tk['day'][c]['n_15'].items()])
    bad = max(bad, *[abs(q['pool'] - out['day'][m]['diff14'][v]['pool']) for v, q in tk['day_diff']['way_14'].items()])
out['diff_from_notebook'] = f(bad); (O / 'numbers_v7.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
F = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['avg'], *q['kt95']); print('largest deviation from the notebook %.1e' % bad)
for t in GROUP: print('BioCLIP 2', t, 'p15 %.2f' % out['bio'][t]['acc']['p15'], {v: (F(q), 'Holm %.4f' % q['p_holm'] if 'p_holm' in q else 'k90 %+.2f %s' % (q['kt90'][0], q['read']), q['decline'][0]) for v, q in out['bio'][t]['n_p15'].items()}); print('   split 100', {k: F(q) for k, q in out['bio'][t]['split_parts']['100'].items()})
print('other network', {t: {m: {v: (F(q), round(q['p'], 4)) for v, q in z.items()} for m, z in y.items()} for t, y in out['other_net'].items()}); print('IoU', out['iou']); print('sensitivity', out['sensitivity']); print('bridge', out['bridge'])
for t in out['group']: print(t); [print('  ', n, q['crop'], {m: tuple(round(q[m][v], 1) for v in ('p40', 'p100')) for m in M4}) for n, q in out['group'][t].items()]
print('held out c', {c: (q['choose'], q['choose_place'], {v: round(x, 2) for v, x in q['n_15'].items()}, F(q['place60']), F(q['place100'])) for c, q in out['held_out']['c'].items()}); print('LLO two ways', out['llo_two_way']); [print(k, q['choose'], {t: {m: round(x, 2) for m, x in q[t].items()} for t in ('nine', 'new')}) for k, q in out['rule'].items()]
for m in M3:
    for t in ('trans_test', 'cis_test'): print('shifted', m, t, {c: {e: (F(q), 'k90 %+.2f' % q['kt90'][0], 'p %.3f' % q['p'], q['decline'][0]) for e, q in out['shift'][m][t][c]['n_15'].items()} for c in ('trial_only', 'both')}, 'loss e15', F(out['shift'][m][t]['trial_only']['loss']['e15']), 'm10', F(out['shift'][m][t]['cross15']['m10']))
    print('days', m, {c: (round(q['way'], 1), q['choose'], round(q['acc15'], 2), {v: round(q['n_15'][v], 2) for v in ('p40', 'p60', 'p100')}, 'error +%.0f%%' % q['err_rise'], q['n_images'], max(q['cls_loss'])) for c, q in out['day'][m].items() if c in GN}, {v: (round(q['pool'], 2), [round(x, 2) for x in q['kt95']], F(q['place']), round(q['place']['p'], 3)) for v, q in out['day'][m]['diff14'].items()})
