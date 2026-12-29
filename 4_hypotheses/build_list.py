# DG11, batch C: list of crops at camera locations outside CCT-20, built from the annotation file only (no image is opened).
#   python build_list.py <caltech_bboxes_20200316.json> <ds.json>    -> new_crop_list.json.gz + SHA-256 hash
import collections, gzip, hashlib, json, sys


def build(bbox, ds):
    im = {i['id']: i for i in bbox['images']}; old = {str(r['loc']) for r in ds}; n = collections.Counter(r['cat'] for r in ds if r['split'] == 'train'); cls = {c for c, k in n.items() if k >= 200}   # classes with at least 200 training crops
    R = [dict(id=a['id'], img=i['file_name'], W=i['width'], H=i['height'], box=a['bbox'], cat=a['category_id'], split='new', loc=str(i['location']), date=i['date_captured'], seq=i['seq_id']) for a in bbox['annotations'] if 'bbox' in a for i in [im[a['image_id']]] if str(i['location']) not in old and a['category_id'] in cls]
    return sorted(R, key=lambda r: (r['img'], r['id']))
code = lambda R: hashlib.sha256(json.dumps(R, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

if __name__ == '__main__':
    from pathlib import Path
    sys.stdout.reconfigure(encoding='utf-8'); R = build(json.load(open(sys.argv[1], encoding='utf-8')), json.load(open(sys.argv[2], encoding='utf-8'))); n = collections.Counter(r['loc'] for r in R); L = [l for l in n if n[l] >= 20]; Q = [r for r in R if r['loc'] in set(L)]
    print(len(R), 'crops,', len({r['img'] for r in R}), 'images,', len(n), 'locations,', len({r['seq'] for r in R}), 'sequences'); print('main analysis (locations with at least 20 crops):', len(Q), 'crops,', len(L), 'locations,', len({r['seq'] for r in Q}), 'sequences; classes', sorted(collections.Counter(r['cat'] for r in Q).items())); print('SHA-256', code(R))
    (Path(__file__).resolve().parent / 'new_crop_list.json.gz').write_bytes(gzip.compress(json.dumps(R, separators=(',', ':')).encode(), 9, mtime=0))
