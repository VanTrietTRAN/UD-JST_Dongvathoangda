# Joins the boxes of Snapshot Serengeti (S1-S6) with the species names by image; keeps only captures with exactly one species
import json,zipfile,collections,sys,csv,io
T=sys.argv[1]; Z=zipfile.ZipFile(T+'/SnapshotSerengetiBboxes_20190903.json.zip'); d=json.loads(Z.read(Z.namelist()[0])); im={i['id']:i for i in d['images']}
C=zipfile.ZipFile(T+'/csv.zip'); cap={}; need={i['file_name'] for i in im.values()}
r=csv.reader(io.TextIOWrapper(C.open('SnapshotSerengeti_v2_1_images.csv'),'utf8')); next(r)
for x in r:
    if x[3] in need: cap[x[3]]=x[1]
print('images with boxes',len(need),'found',len(cap)); nc=set(cap.values()); LB=collections.defaultdict(list)
r=csv.reader(io.TextIOWrapper(C.open('SnapshotSerengeti_v2_1_annotations.csv'),'utf8')); h=next(r); j=h.index('question__species'); jt=h.index('p_users_identified_this_species'); jd=h.index('capture_date_local')
for x in r:
    if x[1] in nc: LB[x[1]].append((x[j],x[jt],x[jd],x[10]))
print('captures',len(nc),'with labels',len(LB)); bb=collections.defaultdict(list)
for a in d['annotations']: bb[a['image_id']].append((a['category_id'],[round(v,1) for v in a['bbox']]))
R=[]; ds=collections.Counter()
for i,v in im.items():
    if i not in bb: ds['no box']+=1; continue
    c=cap.get(v['file_name'])
    if c is None: ds['not in the table']+=1; continue
    L=LB.get(c,[])
    if len({x[0] for x in L})!=1: ds[f'{len({x[0] for x in L})} species']+=1; continue
    s=L[0]; R.append(dict(img=v['file_name'],W=v['width'],H=v['height'],loc=v['location'],cap=c,sp=s[0],p=s[1],day=s[2],n=s[3],box=[b for k,b in bb[i] if k==1],group=sum(k==3 for k,_ in bb[i]),other=sum(k in(2,4) for k,_ in bb[i])))
print(ds,len(R)); json.dump(R,open('raw.json','w')); q=[r for r in R if r['box'] and not r['other']]; print('usable images',len(q),'boxes',sum(len(r['box']) for r in q),'sites',len({r['loc'] for r in q}))
c=collections.Counter(); a=collections.Counter(); st=collections.defaultdict(set)
for r in q: c[r['sp']]+=len(r['box']); a[r['sp']]+=1; st[r['sp']].add(r['loc'])
for s,n in c.most_common(): print(s,n,a[s],len(st[s]))
