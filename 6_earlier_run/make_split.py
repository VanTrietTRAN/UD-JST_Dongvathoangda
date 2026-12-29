# Splits Snapshot Serengeti like CCT20: new sites (TRANS) and seen sites (CIS, odd/even days). Fixed before the features were extracted.
import json,collections,random,hashlib,re
R=json.load(open('raw.json')); rng=random.Random(2027); EXCLUDED={'otherBird','reptiles','rodents','blank','human'}; G={'lionFemale':'lion','lionMale':'lion'}
Q=[]
for r in R:
    if r['sp'] in EXCLUDED or r['other'] or r['group'] or not r['box'] or float(r['p'] or 0)<.8 or not re.match(r'\d{4}-\d\d-\d\d$',r['day']): continue
    b=[x for x in r['box'] if min(x[2],x[3])>=48]
    if b: Q.append(dict(r,sp=G.get(r['sp'],r['sp']),box=b))
print('images accepted',len(Q)); by=collections.defaultdict(list); [by[r['cap']].append(r) for r in Q]; Q=[rng.choice(sorted(v,key=lambda r:r['img'])) for k,v in sorted(by.items())]; print('one image per capture',len(Q))
S=sorted({r['loc'] for r in Q}); rng.shuffle(S); TE=set(S[:60]); VA=set(S[60:70]); print('sites',len(S))
C=[]
for r in Q:
    s='trans_test' if r['loc'] in TE else 'trans_val' if r['loc'] in VA else ('train' if int(r['day'][-2:])%2==0 else 'cis_test')
    for b in rng.sample(r['box'],min(3,len(r['box']))): C.append(dict(img=r['img'],W=r['W'],H=r['H'],loc=r['loc'],cap=r['cap'],date=r['day'],cat=r['sp'],box=b,split=s))
rng.shuffle(C); n=collections.Counter(); D=[]
for c in C:   # at most 40 crops per species, site and set
    k=(c['cat'],c['loc'],c['split'])
    if n[k]<40: n[k]+=1; D.append(c)
tr=collections.Counter(c['cat'] for c in D if c['split']=='train'); st=collections.defaultdict(set); [st[c['cat']].add(c['loc']) for c in D if c['split']=='trans_test']; te=collections.Counter(c['cat'] for c in D if c['split']=='trans_test')
CL=sorted(k for k in tr if tr[k]>=100 and len(st[k])>=10 and te[k]>=50); D=[c for c in D if c['cat'] in CL]; o=['train','cis_test','trans_val','trans_test']; D.sort(key=lambda c:(o.index(c['split']),c['img'],c['box']))
for i,c in enumerate(D): c['id']=i
fo=sorted({c['loc'] for c in D if c['split']=='train'}); rng.shuffle(fo); F={l:i%10 for i,l in enumerate(fo)}
for c in D: c['fold']=F.get(c['loc'],-1)
cc=lambda s:collections.Counter(c['cat'] for c in D if c['split']==s)
for s in o: q=[c for c in D if c['split']==s]; print(s,len(q),'images',len({c['img'] for c in q}),'sites',len({c['loc'] for c in q}),'species',len(cc(s)))
A,B,E=cc('train'),cc('cis_test'),cc('trans_test'); print(len(CL)); [print(k,A[k],B[k],E[k],len(st[k])) for k in CL]
assert not {c['loc'] for c in D if c['split']=='trans_test'}&{c['loc'] for c in D if c['split'] in('train','cis_test','trans_val')}; assert not {c['cap'] for c in D if c['split']=='train'}&{c['cap'] for c in D if c['split']=='cis_test'}
s=json.dumps(D); open('ds_ss.json','w').write(s); print(len(D),'images',len({c['img'] for c in D}),len(s)/1e6,'MB',hashlib.sha256(s.encode()).hexdigest()[:16])
