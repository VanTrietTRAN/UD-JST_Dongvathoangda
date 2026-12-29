# Run 12: fine-tuning with RandomResizedCrop, seeds 1 and 2, together with seed 0 of run 11. The way of reading was fixed before the run, in the first cell of 1_notebooks/run12_random_resized_crop_seeds.ipynb.
# Main result: 100% padding minus 15% padding, mean of the three seeds for each location, 95% t interval over the 53 new locations with at least 20 crops. The rank test and the entry seeds_1_2 (without seed 0) were added after seeing the results.
import io, json, sys, zipfile, numpy as np; from pathlib import Path; from scipy import stats
O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / '2_results' / f'DG11_run{k}.zip') for k in (2, 6, 11, 12)}; J = lambda k, t: json.loads(Z[k].read(f'results/{t}.json')); A = lambda k, t: np.load(io.BytesIO(Z[k].read(f'results/{t}.npz')), allow_pickle=False)
D = J(2, 'ds'); L = sorted({r['cat'] for r in D}); R = dict(new=J(2, 'ds_new'), gtt=[r for r in D if r['split'] == 'trans_test']); assert [r['id'] for r in R['new']] == J(12, 'ds_new_id'), 'the order of the crops differs from run 2'
SEEDS, WIDTHS, NAME, SET = (0, 1, 2), ('p15', 'p100'), dict(s='ViT-S', r='ResNet-50'), dict(new='53 new locations', gtt='9 TRANS Test locations'); out = {}
def summary(d): n = len(d); h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / n ** .5; return dict(avg=float(d.mean()), kt95=[float(d.mean() - h), float(d.mean() + h)], p=float(stats.ttest_1samp(d, 0).pvalue), p_rank_test=float(stats.wilcoxon(d).pvalue), decline=int((d < 0).sum()), n=n)
for m in 'sr':
    out[m] = {}
    for t in ('new', 'gtt'):
        y = np.array([L.index(r['cat']) for r in R[t]]); lo = np.array([str(r['loc']) for r in R[t]]); places = [u for u in np.unique(lo) if (lo == u).sum() >= 20]; place = lambda f: 100 * np.array([(f == y)[lo == u].mean() for u in places])
        a = {(v, s): place(A(11 if s == 0 else 12, f'rrc_{m}_{v}_{s}')[f'label_{t}']) for v in WIDTHS for s in SEEDS}; c = {(v, s): place(A(6, f'ft_{m}_cal_{v}_{s}')[f'label_{t}']) for v in WIDTHS for s in SEEDS}
        avg = lambda q, v, S=SEEDS: np.mean([q[v, s] for s in S], 0); loss, old = avg(a, 'p100') - avg(a, 'p15'), avg(c, 'p100') - avg(c, 'p15')
        out[m][t] = dict(loss=summary(loss), by_seed={str(s): summary(a['p100', s] - a['p15', s]) for s in SEEDS}, seeds_1_2=summary(avg(a, 'p100', (1, 2)) - avg(a, 'p15', (1, 2))), old_loss=summary(old), light_over=summary(loss - old), acc_15=float(avg(a, 'p15').mean()), changed_15=summary(avg(a, 'p15') - avg(c, 'p15')))
(O / 'numbers_run12.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8'); f = lambda q: '%+.2f [%+.2f; %+.2f]' % (q['avg'], *q['kt95'])
for m in 'sr':
    for t in ('new', 'gtt'):
        q = out[m][t]; print(f"{NAME[m]}, {SET[t]} (n={q['loss']['n']}): change 100% − 15%, three seeds", f(q['loss']), f"p = {q['loss']['p']:.4f}, rank test p = {q['loss']['p_rank_test']:.4f}, lower at {q['loss']['decline']} locations"); print('   by seed', {s: f(z) for s, z in q['by_seed'].items()}, '| seeds 1 and 2 only', f(q['seeds_1_2'])); print('   recipe of the paper', f(q['old_loss']), '| milder by', f(q['light_over']), '| 15% padding:', round(q['acc_15'], 2), 'change from the recipe of the paper', f(q['changed_15']))
