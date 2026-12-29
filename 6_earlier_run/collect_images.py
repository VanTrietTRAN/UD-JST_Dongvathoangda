# DG11, earlier run - collects the images of CCT20 (official small version) and Snapshot Serengeti (reduced to 1,024 px), and MegaDetector v5b boxes for CCT20. All sources are CDLA-Permissive.
import subprocess,os,json,zipfile,io,time,hashlib,sys,collections,numpy as np; from PIL import Image; from concurrent.futures import ThreadPoolExecutor,ProcessPoolExecutor
t0=time.time(); B='https://storage.googleapis.com/public-datasets-lila'; O='/kaggle/working'; os.makedirs('/tmp/s',exist_ok=True); os.makedirs('/tmp/c/ann',exist_ok=True); os.chdir('/tmp/s'); sh=lambda c:subprocess.run(c,shell=True,check=True)
def say(s): print(f'{time.time()-t0:.0f}s',s,flush=True)
S=B+'/snapshotserengeti-v-2-0'; sh(f'curl -fsSL --retry 5 -O {S}/SnapshotSerengetiBboxes_20190903.json.zip && curl -fsSL --retry 5 -o csv.zip {S}/SnapshotSerengeti_S1-11_v2_1.csv.zip')
HERE=os.path.dirname(os.path.abspath(__file__)); sh(f'{sys.executable} -X utf8 {HERE}/merge_boxes.py /tmp/s && {sys.executable} -X utf8 {HERE}/make_split.py')
b=open('ds_ss.json').read(); assert hashlib.sha256(b.encode()).hexdigest()[:16]=='cc426cc448928b63'; D=json.loads(b); open(O+'/ds_ss.json','w').write(b); F=sorted({c['img'] for c in D}); say(('SS images',len(F)))
import requests; se=requests.Session(); se.mount('https://',requests.adapters.HTTPAdapter(pool_maxsize=48,max_retries=5))
def download(f):
    for k in range(6):
        try:
            r=se.get(f'{B}/snapshotserengeti-unzipped/{f}',timeout=60); r.raise_for_status(); I=Image.open(io.BytesIO(r.content)); I.draft('RGB',(1024,768)); I=I.convert('RGB'); s=I.size; I=I.resize((1024,round(I.height*1024/I.width)),Image.BOX) if I.width>1024 else I; q=io.BytesIO(); I.save(q,'JPEG',quality=95); return f,q.getvalue(),s
        except Exception as e: err=e; time.sleep(2*k+1)
    return f,None,str(err)
failed=[]
with zipfile.ZipFile(O+'/ss.zip','w',zipfile.ZIP_STORED) as z,ThreadPoolExecutor(40) as ex:
    for n,(f,x,s) in enumerate(ex.map(download,F)):
        if x is None: failed.append((f,s))
        else: z.writestr(f,x)
        if n%1500==0: say((n,len(F),s,'errors',len(failed)))
say(('SS done, errors',failed[:5],len(failed),os.path.getsize(O+'/ss.zip')/1e9)); assert not failed
U=B+'/caltechcameratraps/'; sh(f'curl -fsSL --retry 5 {U}eccv_18_annotations.tar.gz | tar xz -C /tmp/c/ann'); sh(f'curl -fsSL --retry 5 {U}eccv_18_all_images_sm.tar.gz | tar xz -C /tmp/c'); say('CCT unpacked')
A='/tmp/c/ann/eccv_18_annotation_files/'; SP=['train','cis_val','cis_test','trans_val','trans_test']; R=[]
for s in SP:
    d=json.load(open(A+s+'_annotations.json')); im={i['id']:i for i in d['images']}; names={c['id']:c['name'] for c in d['categories']}
    for a in d['annotations']:
        if 'bbox' in a: i=im[a['image_id']]; R.append(dict(id=a['id'],img=i['file_name'],W=i['width'],H=i['height'],box=a['bbox'],cat=names[a['category_id']],split=s,loc=str(i['location']),date=i['date_captured'],cap=i['seq_id']))
R.sort(key=lambda r:(SP.index(r['split']),r['img'],str(r['id']))); assert len(R)==48103
sh('curl -fsSL --retry 5 -A Mozilla/5.0 -o md.zip https://lila.science/public/lila-md-results/caltech-camera-traps_mdv5b.0.0_results.json.zip'); Z=zipfile.ZipFile('md.zip'); M=json.loads(Z.read(Z.namelist()[0])); print(M.get('info'),M.get('detection_categories'),len(M['images']),str(M['images'][0])[:300]); need={r['img'] for r in R}; MD={}
for x in M['images']:
    f=os.path.basename(x['file'])
    if f in need: MD[f]=[(d['conf'],d['bbox']) for d in (x.get('detections') or []) if float(d['conf'])>=.05]
print('images with MD results',len(MD),'/',len(need)); th=collections.Counter()
def iou(a,b): w=min(a[2],b[2])-max(a[0],b[0]); h=min(a[3],b[3])-max(a[1],b[1]); i=max(w,0)*max(h,0); return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i)
for r in R:
    x,y,w,h=r['box']; g=(x,y,x+w,y+h); best=max(((iou(g,(p[0]*r['W'],p[1]*r['H'],(p[0]+p[2])*r['W'],(p[1]+p[3])*r['H'])),c,p) for c,p in MD.get(r['img'],[])),default=None)
    if best and best[0]>0: r['md']=[best[2][0]*r['W'],best[2][1]*r['H'],best[2][2]*r['W'],best[2][3]*r['H']]; r['md_iou']=round(best[0],4); r['md_c']=best[1]
    th['>=.5' if r.get('md_iou',0)>=.5 else '>0' if 'md' in r else 'none']+=1
print('MD boxes',th); json.dump(R,open(O+'/ds_cct.json','w')); say('MD boxes done')
with zipfile.ZipFile(O+'/cct.zip','w',zipfile.ZIP_STORED) as z:
    for f in sorted(need): z.write('/tmp/c/eccv_18_all_images_sm/'+f,f)
say((len(need),'CCT images',os.path.getsize(O+'/cct.zip')/1e9,'DONE'))
