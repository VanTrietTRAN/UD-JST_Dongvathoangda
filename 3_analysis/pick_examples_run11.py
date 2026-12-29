# DG11 run 11: picks the example images by a fixed rule, from existing predictions of the frozen ViT-B (10 runs, 224 px).   python pick_examples_run11.py  ->  examples_run11.json
#   group A, Caltech, 53 locations: right in all 10 runs at 15% padding, wrong in all 10 at 100%.   group B, Serengeti, animals with a box side under 64 px (1,024 px images): wrong in all 10 runs at 15%, right in all 10 at 100%.
#   Drawn at random with seed 11, one image per camera location, at most two per species, 8 images per group. The order of drawing is the order used in the figure.
import collections, io, json, sys, zipfile, numpy as np; from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8'); O = Path(__file__).resolve().parent; Z = {k: zipfile.ZipFile(O.parent / f'2_results/DG11_run{k}.zip') for k in ('2', '5')}; J = lambda k, t: json.loads(Z[k].read(f'results/{t}.json')); N = lambda k, t: np.load(io.BytesIO(Z[k].read(f'results/{t}.npy'))).astype(int)
CAL = {1: 'opossum', 3: 'raccoon', 5: 'squirrel', 6: 'bobcat', 7: 'skunk', 8: 'dog', 9: 'coyote', 10: 'rabbit', 11: 'bird', 16: 'cat', 21: 'badger', 33: 'car', 34: 'deer', 51: 'fox', 99: 'rodent'}
D, M, S = J('2', 'ds'), J('2', 'ds_new'), J('5', 'ds_ser'); LC, LS = sorted({r['cat'] for r in D}), sorted({r['cat'] for r in S if r['split'] == 'train'}); K = [r for r in S if r['split'] == 'check']; out = []
for group, R, L, a, b, dk in (('A', M, LC, N('2', 'new_b_p15'), N('2', 'new_b_p100'), lambda r: True), ('B', K, LS, N('5', 'e5_b_p15'), N('5', 'e5_b_p100'), lambda r: (r['box'][2] * r['box'][3]) ** .5 * 1024 / max(r['W'], r['H']) < 64)):
    y = np.array([L.index(r['cat']) for r in R]); lo = collections.Counter(str(r['loc']) for r in R); u, v = (a == y).sum(0), (b == y).sum(0); right, wrong = (u, v) if group == 'A' else (v, u); p = b if group == 'A' else a
    k = [i for i, r in enumerate(R) if right[i] == 10 and wrong[i] == 0 and lo[str(r['loc'])] >= 20 and dk(r)]; g = np.random.default_rng(11); g.shuffle(k); place, species, choose = set(), collections.Counter(), []
    for i in k:
        r = R[i]
        if str(r['loc']) in place or species[r['cat']] >= 2: continue
        place.add(str(r['loc'])); species[r['cat']] += 1; t = lambda c: CAL[c] if group == 'A' else str(c); q = collections.Counter(p[:, i]).most_common(1)[0][0]; choose.append(dict(group=group, id=str(r['id']), img=r['img'], W=r['W'], H=r['H'], box=r['box'], loc=str(r['loc']), date=r['date'], species=t(r['cat']), pred_wrong=t(L[q]), side=round((r['box'][2] * r['box'][3]) ** .5 * 1024 / max(r['W'], r['H']))))
        if len(choose) == 8: break
    print(group, len(k), 'eligible crops;', len({str(R[i]['loc']) for i in k}), 'locations; picked', [(c['species'], c['pred_wrong'], c['side'], c['date'][11:16]) for c in choose]); out += choose
(O / 'examples_run11.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
