# Additional: change at 100% padding by animal size, all crops.   python analysis_v19.py  ->  numbers_v19.json
import json, sys, numpy as np; from pathlib import Path
O = Path(__file__).resolve().parent; g = {'__file__': str(O / 'analysis_v16.py'), '__name__': 'v16'}; exec(compile((O / 'analysis_v16.py').read_text(encoding='utf-8').split('# ---- no padding versus 15%')[0], 'v16', 'exec'), g); X, keep, place, summary, ch = [g[k] for k in ('X', 'keep', 'place', 'summary', 'ch')]
# Animal size: square root of the box area, measured on images with a long side of 1,024 px. Camera locations with at least 10 crops of the size group, one vote per location. The four size groups are those of numbers_v10.json
box_px = {t: np.array([(r['box'][2] * r['box'][3]) ** .5 * 1024 / max(r['W'], r['H']) for r in X[t]]) for t in ('c53', 'ser')}
out = {'by_size': {t: {f'{a}-{b}': {'crop': int(k.sum()), **{m: summary(place(t, ch(m, 'p100', 'p15', t), k, 10)) for m in 'bsrc'}} for a, b in ((0, 64), (64, 128), (128, 256), (256, 2000)) for k in [keep[t] & (box_px[t] >= a) & (box_px[t] < b)]} for t in box_px}}
(O / 'numbers_v19.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8'); sys.stdout.reconfigure(encoding='utf-8')
for t, z in out['by_size'].items(): [print(t, k, q['crop'], {m: '%+.2f [%+.2f; %+.2f] n=%d' % (q[m]['avg'], *q[m]['kt95'], q[m]['n']) for m in 'bsrc'}) for k, q in z.items()]
