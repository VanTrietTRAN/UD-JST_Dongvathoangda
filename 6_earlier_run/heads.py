# DG11, earlier run - classification heads on the frozen features (CPU, 4 processes). results/pr_<dataset>_<network>_<job>.npz: predictions as int8 (seed, crop outside the training set)
import os, sys, json, glob, time, numpy as np, torch; torch.set_num_threads(1); t0 = time.time()
TRIAL = os.environ.get('TRIAL') == '1'; O = os.environ.get('OUT_DIR', '/kaggle/working/results'); os.makedirs(O, exist_ok=True)
SOURCE = os.environ.get('SOURCE') or os.path.dirname(glob.glob('/kaggle/input/**/ds_cct.json', recursive=True)[0]); FEAT = os.environ.get('FEATURES') or os.path.dirname(glob.glob('/kaggle/input/**/ft_frozen_cct_b.npy', recursive=True)[0])
def load(ds): R = json.load(open(f'{SOURCE}/ds_{ds}.json')); cl = sorted({r['cat'] for r in R}); return R, np.array([cl.index(r['cat']) for r in R]), len(cl), np.array([r['split'] == 'train' for r in R])
class Cos(torch.nn.Module):
    def __init__(s, D, K): super().__init__(); s.w = torch.nn.Parameter(torch.randn(K, D) * .01); s.a = torch.nn.Parameter(torch.tensor(np.log(16.), dtype=torch.float32))
    def forward(s, x): return s.a.exp() * torch.nn.functional.normalize(x, dim=1) @ torch.nn.functional.normalize(s.w, dim=1).T
class MLP(torch.nn.Module):   # nonlinear branch added to the linear head
    def __init__(s, D, K): super().__init__(); s.l = torch.nn.Linear(D, K); s.f = torch.nn.Sequential(torch.nn.LayerNorm(D), torch.nn.Linear(D, 256), torch.nn.GELU(), torch.nn.Dropout(.1), torch.nn.Linear(256, K))
    def forward(s, x): return s.l(x) + s.f(x)
class Adapter(torch.nn.Module):   # bottleneck adapter with a skip connection before the linear head
    def __init__(s, D, K): super().__init__(); s.a = torch.nn.Sequential(torch.nn.Linear(D, 64), torch.nn.GELU(), torch.nn.Linear(64, D)); s.l = torch.nn.Linear(D, K)
    def forward(s, x): return s.l(x + s.a(x))
def fit(X, t, K, seed, head='linear', loss='capped', ep=10, lr=1e-3, wd=1e-4, bs=64):
    torch.manual_seed(seed); D = X.shape[1]; m = dict(linear=torch.nn.Linear, cos=Cos, mlp=MLP, adapter=Adapter)[head](D, K); n = np.bincount(t, minlength=K); w = len(t) / (K * np.maximum(n, 1)); w = dict(capped=np.minimum(w, 10), free=w, none=np.ones(K), logit=np.ones(K))[loss]; w = torch.tensor(w, dtype=torch.float32); pr = torch.tensor(np.log(np.maximum(n, 1) / len(t)), dtype=torch.float32) if loss == 'logit' else 0
    X, t = torch.from_numpy(X), torch.from_numpy(t); o = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd, foreach=True)
    for _ in range(1 if TRIAL else ep):
        p = torch.randperm(len(X))
        for i in range(0, len(X), bs): j = p[i:i + bs]; o.zero_grad(); torch.nn.functional.cross_entropy(m(X[j]) + pr, t[j], weight=w).backward(); o.step()
    return m.eval()
@torch.no_grad()
def predict(m, X): return torch.cat([m(torch.from_numpy(X[i:i + 8192])).argmax(1) for i in range(0, len(X), 8192)]).numpy().astype(np.int8)
def job(a):
    ds, mk, v, kind = a; R, y, K, tr = load(ds); V = json.load(open(f'{FEAT}/styles_{ds}.json')); F = np.load(f'{FEAT}/ft_frozen_{ds}_{mk}.npy', mmap_mode='r')[:, V.index(v)].astype(np.float32); out = {}
    if kind == 'main': out['P'] = np.stack([predict(fit(F[tr], y[tr], K, s), F[~tr]) for s in range(10)])
    elif kind == 'llo':   # leaves out each camera site (CCT20: 10 sites) or group of sites (SS: 10 groups) of the training set
        g = np.array([r.get('fold', r['loc']) if ds == 'ss' else r['loc'] for r in R]).astype(str); H = np.full((3, len(y)), -1, np.int8)
        for l in sorted(set(g[tr])):
            i, j = tr & (g != l), tr & (g == l)
            for s in range(3): H[s, j] = predict(fit(F[i], y[i], K, s), F[j])
        out['P'] = H[:, tr]
    else:
        d, m = kind.split('-'); out['P'] = np.stack([predict(fit(F[tr], y[tr], K, s, d, m), F[~tr]) for s in range(10)])
    np.savez(f'{O}/pr_{ds}_{mk}_{v}_{kind}.npz', **out); sp = np.array([r['split'] for r in R]); q = tr if kind == 'llo' else ~tr; z = out['P'] == y[q]
    return f'{time.time() - t0:.0f}s', *a, {s: round(100 * float(z[:, sp[q] == s].mean()), 2) for s in sorted(set(sp[q])) if (sp[q] == s).any()}
if __name__ == '__main__':
    import multiprocessing as mp; PAD = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; L = []
    for ds in ('ss', 'cct'):
        for mk in 'bsr':
            L += [(ds, mk, v, 'main') for v in json.load(open(f'{FEAT}/styles_{ds}.json')) if v[0] != 'm' or mk == 'b'] + [(ds, mk, v, 'llo') for v in PAD]
        L += [(ds, 'b', 'p15', k) for k in ('linear-none', 'linear-free', 'linear-logit', 'cos-capped', 'mlp-capped', 'adapter-capped')]
    if TRIAL: L = [x for x in L if x[1] == 'b' and x[2] in ('p15', 'm15')]
    L.sort(key=lambda a: (a[3] == 'llo', a[1] == 'r')); print(len(L), 'jobs', flush=True)
    with mp.get_context('spawn' if TRIAL else 'fork').Pool(4) as ex:
        for r in ex.imap_unordered(job, L): print(*r, flush=True)
    print('DONE')
