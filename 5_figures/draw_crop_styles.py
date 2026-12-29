# Illustration of the crop styles, from the sample images in DG11_run7.zip.   python draw_crop_styles.py  ->  crop_styles.png
import io, zipfile, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from pathlib import Path; from PIL import Image
O = Path(__file__).resolve().parent; I = np.asarray(Image.open(io.BytesIO(zipfile.ZipFile(O.parent / '2_results/DG11_run7.zip').read('results/sample7.png'))).convert('RGB'))
COL = ('p15\n15% padding', 'p100\n100% padding', 'q15\nsquare, 15%', 'q100\nsquare, 100%', 'k100\ngray border', 'm100\nblurred border'); TRIAL = (0, 2, 1, 3, 4, 5); ROW = (4, 6, 9, 13)   # columns and rows taken from sample7.png
f, A = plt.subplots(len(ROW), 6, figsize=(7.2, 5.1)); f.subplots_adjust(left=.004, right=.996, top=.9, bottom=.006, wspace=.03, hspace=.03)
for a, h in zip(A, ROW):
    for b, c in zip(a, TRIAL): b.imshow(I[224 * h:224 * (h + 1), 224 * c:224 * (c + 1)]); b.axis('off')
[a.set_title(t, fontsize=9) for a, t in zip(A[0], COL)]; f.savefig(O / 'crop_styles.png', dpi=110, facecolor='white')
