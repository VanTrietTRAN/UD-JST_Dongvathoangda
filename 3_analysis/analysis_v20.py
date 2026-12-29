# Run 9: enlarging the 224 px crop with 100% padding itself to 518 px, without extra detail. The way of reading was fixed before the run, in the first cell of 1_notebooks/run9_magnification.ipynb. Computed from the raw predictions, then compared with tk9.json of the notebook.   python analysis_v20.py  ->  numbers_v20.json
import io, json, sys, zipfile, numpy as np; from pathlib import Path
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'analysis_v16.py'), '__name__': 'v16'}; exec(compile((O / 'analysis_v16.py').read_text(encoding='utf-8').split('# ---- no padding versus 15%')[0], 'v16', 'exec'), g); X, y, i9, keep, place, summary, full = [g[k] for k in ('X', 'y', 'i9', 'keep', 'place', 'summary', 'full')]
Z = zipfile.ZipFile(O.parent / '2_results' / 'DG11_run9.zip'); A9 = lambda t: np.load(io.BytesIO(Z.read(f'results/{t}.npy'))); J9 = lambda t: json.loads(Z.read(f'results/{t}.json'))
assert J9('ds_new') == X['c53'] and [r for r in J9('ds_ser') if r['split'] == 'check'] == X['ser'] and not J9('ser_missing_image')
DS = J9('ds'); TE = [r for r in DS if r['split'] != 'train']; assert [r for r in TE if r['split'] == 'trans_test'] == X['c9']
def new(m, v, t): a = A9(f'{dict(c9="p", c53="m", ser="e")[t]}9_{m}_{v}'); return (a if t != 'c9' or a.shape[1] == len(X['c9']) else a[:, i9]).astype(int)
dg = lambda p, t: (p == y[t]).mean(0); out = {'magnify': {}}
for t in ('c9', 'c53', 'ser'):
    H = {}
    for m, b in (('x', 'b'), ('y', 's')):
        h = new(m, 'h100', t); c = {k: dg(q, t) for k, q in dict(h=h, n100=full(b, 'p100', t), n15=full(b, 'p15', t), l100=full(m, 'p100', t), l15=full(m, 'p15', t)).items()}; assert h.shape == (10, len(X[t]))
        H[m] = dict(magnified=c['h'] - c['n100'], detail=c['l100'] - c['h'], total=c['l100'] - c['n100'], n_224_15=c['h'] - c['n15'], n_518_15=c['h'] - c['l15'], loss_224=c['n100'] - c['n15']); q = {k: summary(place(t, d)) for k, d in H[m].items()}; q['percent_magnified'] = 100 * q['magnified']['avg'] / q['total']['avg']; q['acc'] = float(place(t, c['h']).mean()); q['acc_pool'] = float(100 * c['h'].mean()); q['n_pos'] = int((place(t, H[m]['magnified']) > 0).sum()); out['magnify'].setdefault(t, {})[b] = q
    out['magnify'][t]['avg'] = {k: summary(place(t, (H['x'][k] + H['y'][k]) / 2)) for k in H['x']}
a, b = (float(100 * dg(p, 'ser').mean()) for p in (new('y', 'p100', 'ser'), full('y', 'p100', 'ser'))); out['machine_check'] = dict(rerun=a, run_before=b, same_each_prediction=float(100 * (new('y', 'p100', 'ser') == full('y', 'p100', 'ser')).mean())); assert abs(a - b) <= .3
T = J9('tk9'); shift = max(abs(out['magnify'][t][b][k]['avg'] - T[u][m][k]['avg']) + max(abs(p - q) for p, q in zip(out['magnify'][t][b][k]['kt95'], T[u][m][k]['kt95'])) for t, u in (('c9', 'gtt'), ('c53', 'new'), ('ser', 'ser')) for m, b in (('x', 'b'), ('y', 's')) for k in ('magnified', 'detail', 'total'))
(O / 'numbers_v20.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); s = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['avg'], *q['kt95'])
print('machine check', out['machine_check'], '| largest deviation from tk9.json: %.1e' % shift)
for t, z in out['magnify'].items():
    for b, q in z.items(): print(t, b, *([f"acc {q['acc']:.2f}, magnification accounts for {q['percent_magnified']:.0f}%, {q['n_pos']} locations higher"] if b != 'avg' else []), {k: s(v) for k, v in q.items() if isinstance(v, dict)})
