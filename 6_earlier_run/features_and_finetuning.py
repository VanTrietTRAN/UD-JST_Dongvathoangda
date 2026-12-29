# DG11, earlier run - (1) frozen features of three networks for every crop style on CCT20 and Snapshot Serengeti; (2) fine-tuning of ViT-S/14 at four widths, 3 seeds
import os, sys, json, io, time, zipfile, glob, subprocess, threading, collections, numpy as np
TRIAL = os.environ.get('TRIAL') == '1'; O = os.environ.get('OUT_DIR', '/kaggle/working/results'); os.makedirs(O, exist_ok=True); t0 = time.time()
if not TRIAL: subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'timm==1.0.28'], check=True)
import torch, timm; from PIL import Image, ImageFilter; from torch.utils.data import Dataset, DataLoader
SOURCE = os.environ.get('SOURCE') or os.path.dirname(glob.glob('/kaggle/input/**/ds_cct.json', recursive=True)[0]); DEV = [f'cuda:{i}' for i in range(torch.cuda.device_count())] or ['cpu']; print(DEV, SOURCE, flush=True); assert TRIAL or 'cuda' in DEV[0]
PAD = ['p0', 'p5', 'p10', 'p15', 'p20', 'p25', 'p40', 'p60', 'p100']; STYLES = dict(cct=PAD + ['g25', 'b25', 'full', 'm0', 'm10', 'm15', 'm25', 'm60', 'm100'], ss=PAD + ['g25', 'b25', 'full']); FT = ['p0', 'p15', 'p40', 'p100']
def say(*a): print(f'{time.time() - t0:.0f}s', *a, flush=True)
class Crops(Dataset):   # one item is one image; returns all its crops as uint8
    def __init__(s, ds): s.ds = ds; s.R = json.load(open(f'{SOURCE}/ds_{ds}.json')); by = collections.OrderedDict(); [by.setdefault(r['img'], []).append(n) for n, r in enumerate(s.R)]; s.L = list(by.items())[:(24 if TRIAL else None)]; s.z = None
    def __len__(s): return len(s.L)
    def __getitem__(s, k):
        if s.z is None: s.z = zipfile.ZipFile(f'{SOURCE}/{s.ds}.zip')
        f, ns = s.L[k]; I = Image.open(io.BytesIO(s.z.read(f))).convert('RGB'); X = []; J = []; w, h = I.size
        for n in ns:
            r = s.R[n]
            def win(b, p):
                k, q = w / r['W'], h / r['H']; x1, y1, x2, y2 = b[0] * k, b[1] * q, (b[0] + b[2]) * k, (b[1] + b[3]) * q; bw, bh = x2 - x1, y2 - y1
                c = [int(round(max(0, x1 - p * bw))), int(round(max(0, y1 - p * bh))), int(round(min(w, x2 + p * bw))), int(round(min(h, y2 + p * bh)))]; c[0] = min(c[0], w - 1); c[1] = min(c[1], h - 1); c[2] = max(c[2], c[0] + 1); c[3] = max(c[3], c[1] + 1); return c
            for v in STYLES[s.ds]:
                a = v[0]; p = int(v[1:]) / 100 if v != 'full' else 0
                if v == 'full' or (a == 'm' and 'md' not in r): c = I
                elif a in 'pm': c = I.crop(win(r['md'] if a == 'm' else r['box'], p))
                else: e, t = win(r['box'], p), win(r['box'], 0); c = I.crop(e); B = Image.new('RGB', c.size, (128,) * 3) if a == 'g' else c.filter(ImageFilter.GaussianBlur(max(2, .1 * max(c.size)))); B.paste(I.crop(t), (t[0] - e[0], t[1] - e[1])); c = B
                c = c.resize((224, 224), Image.BICUBIC); X.append(np.asarray(c, np.uint8))
                if v in FT: q = io.BytesIO(); c.save(q, 'JPEG', quality=95, subsampling=0); J.append((n, v, q.getvalue()))
        return ns, torch.from_numpy(np.stack(X)), J
M, S = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
def norm(x, d): return (x.to(d, non_blocking=True).permute(0, 3, 1, 2).float() / 255 - M.to(d)) / S.to(d)
N = dict(b='vit_base_patch14_dinov2.lvd142m', s='vit_small_patch14_dinov2.lvd142m', r='resnet50.tv2_in1k'); REF = {'b': 192.8413543701172, 'r': 59.85121154785156}; NET = {}
if os.environ.get('FAKE') != '1':
    for k, d in zip('bsr', (DEV[0], DEV[-1], DEV[-1])):
        m = timm.create_model(N[k], pretrained=True, num_classes=0, **({} if k == 'r' else dict(img_size=224))).eval(); torch.manual_seed(0); x = torch.randn(16, 3, 224, 224)
        with torch.inference_mode(): n = float(np.linalg.norm(m(x).numpy()))
        say(k, 'feature norm', n, 'reference machine', REF.get(k)); assert k not in REF or abs(n - REF[k]) < 2e-3 * REF[k]; NET[k] = (m.to(d), d)
JP = {}
for ds in ('ss', 'cct'):
    D = Crops(ds); V = STYLES[ds]; n = len(D.R); F = {k: np.zeros((n, len(V), m.num_features), np.float16) for k, (m, _) in NET.items()}; ready = np.zeros(n, bool); JP[ds] = {v: {} for v in FT}; buffer = []; done = [0]
    def flush_buffer():
        ns = [a for q in buffer for a in q[0]]; x = torch.cat([q[1] for q in buffer]); buffer.clear(); T = []; RES = {}
        def job(ks):
            for k in ks:
                m, d = NET[k]
                with torch.inference_mode(), torch.autocast('cuda', torch.float16, enabled='cuda' in d): RES[k] = torch.cat([m(norm(x[i:i + 256], d)).float().cpu() for i in range(0, len(x), 256)]).numpy().reshape(len(ns), len(V), -1)
        for ks in ('b', 'sr') if len(DEV) > 1 else ('bsr',): T.append(threading.Thread(target=job, args=([k for k in ks if k in NET],))); T[-1].start()
        [t.join() for t in T]
        for k in NET: F[k][ns] = RES[k]
        ready[ns] = True; done[0] += len(ns)
    for q in DataLoader(D, batch_size=None, num_workers=0 if TRIAL else 4, prefetch_factor=None if TRIAL else 8, shuffle=False):
        buffer.append(q[:2]); [JP[ds][v].__setitem__(a, b) for a, v, b in q[2]]
        if sum(len(a[0]) for a in buffer) >= 64:
            flush_buffer()
            if done[0] % 4000 < 64: say(ds, done[0], n)
    if buffer: flush_buffer()
    assert TRIAL or ready.all()
    for k in NET: assert (np.abs(F[k][ready]).sum(-1) > 0).all() and np.isfinite(F[k]).all(); np.save(f'{O}/ft_frozen_{ds}_{k}.npy', F[k])
    json.dump(V, open(f'{O}/styles_{ds}.json', 'w')); say(ds, 'features done'); del F
NET.clear(); torch.cuda.empty_cache()
# ---- fine-tuning: no random scaling, because the width is the variable under study
class Images(Dataset):
    def __init__(s, J, ids, y, aug): s.J, s.i, s.y, s.a = J, ids, y, aug
    def __len__(s): return len(s.i)
    def __getitem__(s, k): return torch.from_numpy(np.asarray(Image.open(io.BytesIO(s.J[s.i[k]])), np.uint8).copy()), int(s.y[s.i[k]])
EP = 1 if TRIAL else 8
def ft(ds, v, sd, d):
    R = json.load(open(f'{SOURCE}/ds_{ds}.json')); cl = sorted({r['cat'] for r in R}); y = np.array([cl.index(r['cat']) for r in R]); K = len(cl); J = JP[ds][v]; tr = [n for n in sorted(J) if R[n]['split'] == 'train'] or sorted(J)[:16]; te = [n for n in sorted(J) if R[n]['split'] != 'train'] or sorted(J)[:16]
    torch.manual_seed(sd); m = timm.create_model(N['s'], pretrained=os.environ.get('FAKE') != '1', num_classes=K, img_size=224).to(d); c = np.bincount(y[tr], minlength=K); w = torch.tensor(np.minimum(len(tr) / (K * np.maximum(c, 1)), 10), dtype=torch.float32, device=d); G = collections.defaultdict(list); L = len(m.blocks) + 1
    for n, p in m.named_parameters(): i = 0 if n.startswith(('cls_token', 'pos_embed', 'patch_embed')) else int(n.split('.')[1]) + 1 if n.startswith('blocks.') else L; G[i, p.ndim > 1].append(p)
    opt = torch.optim.AdamW([dict(params=ps, lr=2e-4 * .75 ** (L - i), weight_decay=.05 if dc else 0) for (i, dc), ps in G.items()]); g = torch.Generator().manual_seed(sd); DL = DataLoader(Images(J, tr, y, 1), 64, shuffle=True, num_workers=0 if TRIAL else 2, drop_last=len(tr) > 64, generator=g, persistent_workers=not TRIAL); T = EP * len(DL); sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / (.1 * T + 1)) * .5 * (1 + np.cos(np.pi * t / T))); sc = torch.amp.GradScaler('cuda', enabled='cuda' in d)
    for e in range(EP):
        for x, t in DL:
            x, t = norm(x, d), t.to(d); fl = torch.rand(len(x), device=d) < .5; x[fl] = x[fl].flip(3); x = x * (1 + .2 * (2 * torch.rand(len(x), 1, 1, 1, device=d) - 1)) + .2 * (2 * torch.rand(len(x), 1, 1, 1, device=d) - 1)
            with torch.autocast('cuda', torch.float16, enabled='cuda' in d): l = torch.nn.functional.cross_entropy(m(x), t, weight=w)
            opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); sc.step(opt); sc.update(); sch.step()
    m.eval(); P = []
    with torch.inference_mode(), torch.autocast('cuda', torch.float16, enabled='cuda' in d):
        for x, t in DataLoader(Images(J, te, y, 0), 512, num_workers=0 if TRIAL else 2): P.append(m(norm(x, d)).argmax(1).cpu().numpy())
    P = np.concatenate(P).astype(np.int8); np.savez(f'{O}/ft_{ds}_{v}_{sd}.npz', p=P, n=np.array(te)); sp = np.array([R[n]['split'] for n in te]); say('FT', ds, v, sd, 'loss', round(float(l), 3), {s: round(100 * float((P == y[te])[sp == s].mean()), 2) for s in sorted(set(sp))})
JOBS = [(ds, v, sd) for sd in range(1 if TRIAL else 3) for ds in ('ss', 'cct') for v in (FT[:2] if TRIAL else FT)]; lock = threading.Lock(); FAILED = []; LIMIT = 4500   # after 75 minutes no new fine-tuning run is started; the rest runs later
def worker(d):
    while True:
        with lock:
            if not JOBS or time.time() - t0 > LIMIT: return
            a = JOBS.pop(0)
        try: ft(*a, d)
        except Exception as e: import traceback; traceback.print_exc(); FAILED.append((a, str(e)))
T = [threading.Thread(target=worker, args=(d,)) for d in DEV]; [t.start() for t in T]; [t.join() for t in T]; json.dump(JOBS, open(f'{O}/remaining.json', 'w')); say('remaining', JOBS); say('errors', FAILED); assert not FAILED; say('DONE')
