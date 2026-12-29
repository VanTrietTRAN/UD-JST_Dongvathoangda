# Checks this repository.   python check_package.py        compares every file with SHA256SUMS.txt (a few seconds)
#                          python check_package.py run    repeats the whole analysis in a temporary folder and compares it with the stored numbers (about three to five minutes, no GPU needed)
import concurrent.futures as cf, hashlib, json, shutil, subprocess, sys, tempfile, time; from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8'); R = Path(__file__).resolve().parent; SKIP = {'SHA256SUMS.txt'}
def fname(): return sorted(p for p in R.rglob('*') if p.is_file() and '.git' not in p.relative_to(R).parts and '__pycache__' not in p.parts and p.name not in SKIP)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    listed = dict(reversed(l.split('  ', 1)) for l in (R / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()); present = {p.relative_to(R).as_posix(): sha(p) for p in fname()}; wrong = [k for k in listed if present.get(k) != listed[k]]; print(len(listed), 'files in the list |', 'missing or different:', wrong or 'none', '| not in the list:', sorted(set(present) - set(listed)) or 'none'); return not wrong
def deviation(a, b, d=''):
    if isinstance(a, dict): return max([(1e9, d + '/missing key')] if set(a) != set(b) else [deviation(a[k], b[k], f'{d}/{k}') for k in a] or [(0, d)])
    if isinstance(a, list): return max([(1e9, d)] if len(a) != len(b) else [deviation(x, y, f'{d}/{i}') for i, (x, y) in enumerate(zip(a, b))] or [(0, d)])
    return (abs(a - b), d) if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a == a and b == b else (0 if a == b or a != a and b != b else 1e9, d)
def rerun():
    T = Path(tempfile.mkdtemp(prefix='dg11_')); t0 = time.time()
    try:
        for d in ('2_results', '3_analysis'): shutil.copytree(R / d, T / d, ignore=shutil.ignore_patterns('__pycache__'))
        old = {p.name: json.loads(p.read_text(encoding='utf-8')) for p in (T / '3_analysis').glob('numbers_*.json')}
        def one(chain):   # scripts in one chain must run one after the other, because later ones use the numbers of earlier ones
            for t in chain:
                q = subprocess.run([sys.executable, '-B', t + '.py'], cwd=T / '3_analysis', capture_output=True, text=True, encoding='utf-8'); print(f'{time.time() - t0:5.0f}s', t, 'done' if q.returncode == 0 else 'ERROR\n' + q.stderr[-1500:], flush=True)
                if q.returncode: return False
            return True
        with cf.ThreadPoolExecutor(3) as ex: ok = all(ex.map(one, (['numbers_paper', 'analysis_v4', 'analysis_v5'], ['analysis_v6', 'analysis_v9'], ['analysis_v7', 'analysis_v8'])))
        ok = ok and one(['analysis_v10', 'analysis_v12', 'analysis_v15', 'analysis_v16', 'analysis_v17', 'analysis_v18', 'analysis_v19', 'analysis_v20'])
        with cf.ThreadPoolExecutor(3) as ex: ok = ok and all(ex.map(one, (['analysis_v21', 'analysis_v22'], ['analysis_run10', 'pick_examples_run11', 'analysis_run12'], ['analysis_run11', 'analysis_v24'])))   # these chains do not depend on each other
        ok = ok and one(['paper_tables'])
        for n, a in sorted(old.items()): l, cell = deviation(a, json.loads((T / '3_analysis' / n).read_text(encoding='utf-8'))); ok = ok and l < 1e-6; print(f'  {n}: largest deviation {l:.1e}', '' if l < 1e-6 else cell)
        for n in ('paper_tables.md', 'examples_run11.json'): b = (R / '3_analysis' / n).read_text(encoding='utf-8') == (T / '3_analysis' / n).read_text(encoding='utf-8'); ok = ok and b; print(f'  {n} identical:', b)
        return ok
    finally: shutil.rmtree(T, ignore_errors=True)
if __name__ == '__main__':
    if sys.argv[1:] == ['write']: (R / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(R).as_posix()}\n' for p in fname()), encoding='utf-8', newline='\n'); print('SHA256SUMS.txt written')
    else: ok = rerun() if sys.argv[1:] == ['run'] else check(); print('OK' if ok else 'NOT OK'); sys.exit(not ok)
