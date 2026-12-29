"""Earlier run of the group on another split of Snapshot Serengeti (Section 4.7): change in accuracy from a padding of 15%, by camera site.
Usage: python numbers_earlier_run.py            (reads results_earlier_run.json and ds_ss.zip next to this file)"""
import collections, json, zipfile
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
d = json.loads((HERE / 'results_earlier_run.json').read_text(encoding='utf-8'))['ss']
R = [r for r in json.loads(zipfile.ZipFile(HERE / 'ds_ss.zip').read('ds_ss.json')) if r['split'] == 'trans_test']
n = collections.Counter(str(r['loc']) for r in R); u = sorted(n); g = np.array([n[s] >= 20 for s in u])
print('species', len({r['cat'] for r in R}), '| test sites', len(u), '| with at least 20 crops', g.sum())
for m, t in (('b', 'ViT-B'), ('s', 'ViT-S'), ('r', 'ResNet-50')):
    for v in ('p0', 'p40', 'p100'):
        x = np.array(d[m]['d'][v]['trans_test']['sites'])[g]
        print(f'{t} {v}: {x.mean():+.2f} +- {stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5:.2f}')
