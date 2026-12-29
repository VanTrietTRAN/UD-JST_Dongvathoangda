# DG11, earlier run - statistics. python statistics_earlier_run.py <folder with pr_*.npz> <folder with ds_*.json> <out.json> [B]
# Units of the bootstrap: camera sites (main), captures (secondary). Choice of the width: each site or group of sites of the training set is left out in turn, plain mean over the sites.
import sys, json, glob, os, numpy as np
from scipy import stats
RES, DS, OUT_FILE = sys.argv[1:4]; B = int(sys.argv[4]) if len(sys.argv) > 4 else 2000; PAD = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; REF = 'p15'; OUT = {}
def get(ds, mk, v, k):
    f = f'{RES}/pr_{ds}_{mk}_{v}_{k}.npz'; return np.load(f)['P'] if os.path.exists(f) else None
def bs(D, g, rng):   # D: correct answers minus those of the reference for every crop (mean over the runs); g: unit
    u, i = np.unique(g, return_inverse=True); n = np.bincount(i); s = np.bincount(i, weights=D); w = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=B); return 100 * (w @ s) / (w @ n)
for ds in ('cct', 'ss'):
    R = json.load(open(f'{DS}/ds_{ds}.json')); cl = sorted({r['cat'] for r in R}); y = np.array([cl.index(r['cat']) for r in R]); sp = np.array([r['split'] for r in R]); tr = sp == 'train'; loc = np.array([str(r['loc']) for r in R]); cap = np.array([r['cap'] for r in R]); fo = np.array([str(r.get('fold', r['loc']) if ds == 'ss' else r['loc']) for r in R]); O = OUT[ds] = {}
    for mk in 'bsr':
        V = [v for v in PAD + ['g25', 'b25', 'full', 'm0', 'm10', 'm15', 'm25', 'm60', 'm100'] if get(ds, mk, v, 'main') is not None]
        if REF not in V: continue
        o = O[mk] = dict(acc={}, d={}, rec={}, chosen={}); yy, ss, ll, cc = y[~tr], sp[~tr], loc[~tr], cap[~tr]; H = {v: get(ds, mk, v, 'main') == yy for v in V}
        for k in ('linear-none', 'linear-free', 'linear-logit', 'cos-capped', 'mlp-capped', 'adapter-capped'):
            z = get(ds, mk, REF, k)
            if z is not None: H[k] = z == yy
        for s in ('cis_test', 'trans_test'):
            m = ss == s; rng = np.random.default_rng(0); C = [c for c in range(len(cl)) if (yy[m] == c).sum() >= 20]
            for v, h in H.items():
                a = 100 * h[:, m].mean(1); o['acc'].setdefault(v, {})[s] = [float(a.mean()), float(a.std(ddof=1))]; o['rec'].setdefault(v, {})[s] = float(100 * np.mean([h[:, m][:, yy[m] == c].mean() for c in C]))
                r = 'm15' if v[0] == 'm' and v[1:].isdigit() else REF
                if v == r and v == REF: continue
                r = REF; D = h[:, m].mean(0) - H[r][:, m].mean(0); q = {}
                for n, g in (('site', ll[m]), ('cap', cc[m])): x = bs(D, g, rng); q[n] = np.percentile(x, [2.5, 97.5]).tolist()
                b = 100 * H[r][:, m].mean(1); q.update(d=float(100 * D.mean()), p=float(stats.ttest_rel(a, b).pvalue), sites=[round(float(100 * D[ll[m] == l].mean()), 2) for l in sorted(set(ll[m]))]); q['nsite'] = len(q['sites']); q['n_better'] = int(np.sum(np.array(q['sites']) > 0)); o['d'].setdefault(v, {})[s] = q
        L = {v: get(ds, mk, v, 'llo') for v in PAD}; L = {v: x == y[tr] for v, x in L.items() if x is not None}
        if L:
            U = sorted(set(fo[tr])); T = {v: float(100 * np.mean([x[:, fo[tr] == l].mean() for l in U])) for v, x in L.items()}; o['llo'] = T; ch = max(T, key=T.get); W = [v for v in PAD if v in V]; ac = lambda s: max(W, key=lambda v: o['acc'][v][s][0]); o['chosen'] = dict(llo=ch, cis=ac('cis_test'), trans=ac('trans_test'), acc_llo=o['acc'][ch]['trans_test'][0], acc_cis=o['acc'][ac('cis_test')]['trans_test'][0], acc_best=o['acc'][ac('trans_test')]['trans_test'][0])
        print(ds, mk, 'chosen', o['chosen'])
        for v in H: d = o['d'].get(v, {}).get('trans_test'); e = o['d'].get(v, {}).get('cis_test'); print(f"  {v:9s} CIS {o['acc'][v]['cis_test'][0]:.2f}±{o['acc'][v]['cis_test'][1]:.2f} TRANS {o['acc'][v]['trans_test'][0]:.2f}±{o['acc'][v]['trans_test'][1]:.2f} rec {o['rec'][v]['trans_test']:.1f}" + ('' if not d else f" | dT {d['d']:+.2f} sites[{d['site'][0]:+.2f},{d['site'][1]:+.2f}] {d['n_better']}/{d['nsite']} dC {e['d']:+.2f} [{e['site'][0]:+.2f},{e['site'][1]:+.2f}]"), '' if v not in o.get('llo', {}) else f"llo {o['llo'][v]:.2f}")
    ft = {}
    for f in glob.glob(f'{RES}/ft_{ds}_*.npz'): z = np.load(f); _, _, v, s = os.path.basename(f)[:-4].split('_'); ft.setdefault(v, {})[int(s)] = z['p'] == y[z['n']]
    if ft:
        O['ft'] = {}; yy, ss, ll = y[~tr], sp[~tr], loc[~tr]
        for v in ft: ft[v] = np.stack([ft[v][s] for s in sorted(ft[v])])
        for v in [p for p in PAD if p in ft]:
            for s in ('cis_test', 'trans_test'):
                m = ss == s; a = 100 * ft[v][:, m].mean(1); q = dict(acc=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else 0.)
                if v != REF and REF in ft: D = ft[v][:, m].mean(0) - ft[REF][:, m].mean(0); q.update(d=float(100 * D.mean()), site=np.percentile(bs(D, ll[m], np.random.default_rng(0)), [2.5, 97.5]).tolist())
                if v == 'p100': D = ft[v][:, m].mean(0) - ft['p0'][:, m].mean(0); q.update(d0=float(100 * D.mean()), site0=np.percentile(bs(D, ll[m], np.random.default_rng(0)), [2.5, 97.5]).tolist())
                O['ft'].setdefault(v, {})[s] = q
        print(ds, 'FT', json.dumps(O['ft']))
json.dump(OUT, open(OUT_FILE, 'w'), indent=1)
