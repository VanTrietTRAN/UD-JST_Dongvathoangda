# Figure 1.   python draw_figure_1.py  ->  fig1_windows.png
#   (a) the crops as given to the network, from the sample images in DG11_run5.zip.   (b), (c) one case that the frozen ViT-B gets right in all ten runs at one width and wrong in all ten at the other, from DG11_run11.zip.
#   The two cases in the lower row are the first image of each group in the random order of drawing (3_analysis/pick_examples_run11.py), not picked by hand. The four lower panels are brightened in the same way (gamma 0.6) for print.
import io, json, zipfile, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont
from matplotlib.patches import Rectangle
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
O = Path(__file__).resolve().parent; K = O.parent / '2_results'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman'], 'mathtext.fontset': 'stix', 'font.size': 9})

# ---- row (a): row 6 of sample_newm (squirrel, location 24, Caltech); the 100% window does not touch the image edge. Drawn together with row 8 of sample_ser, then only the upper half is kept, to preserve the panel size
Z = zipfile.ZipFile(K / 'DG11_run5.zip'); cell = lambda t, h: [np.asarray(Image.open(io.BytesIO(Z.read(f'results/{t}.png'))).convert('RGB'))[224 * h:224 * (h + 1), 224 * c:224 * (c + 1)] for c in range(5)]
f, A = plt.subplots(2, 5, figsize=(3.25, 1.42)); f.subplots_adjust(left=.052, right=.998, top=.872, bottom=.004, wspace=.045, hspace=.045)
for h, (t, k, name) in enumerate((('sample_newm', 5, '(a) Caltech'), ('sample_ser', 7, '(b) Serengeti'))):
    for c, x in enumerate(cell(t, k)):
        a = A[h, c]; a.imshow(x, interpolation='lanczos'); a.set_xticks([]); a.set_yticks([]); a.spines[:].set_visible(False)
        if c == 3:   # draws the box and the two narrow windows on the widest window
            for p, net, sample in ((0, '-', '#1f6fd6'), (.15, '-', 'white'), (.4, (0, (3, 2)), 'white')): e = 224 * (1 - p) / 3; a.add_patch(Rectangle((e, e), 224 * (1 + 2 * p) / 3, 224 * (1 + 2 * p) / 3, fill=False, ec=sample, lw=.8, ls=net))
        if h == 0: a.set_title(('α = 0', '0.15', '0.40', '1.00', '1.00, gray')[c], fontsize=8.5, pad=3)
    A[h, 0].set_ylabel(name, fontsize=8, labelpad=2)
b = io.BytesIO(); f.savefig(b, dpi=600, facecolor='white'); above = Image.open(b).convert('RGB')

# ---- row (b), (c)
z = np.load(io.BytesIO(zipfile.ZipFile(K / 'DG11_run11.zip').read('results/figure/figure11.npz'))); T = json.loads(str(z['info'])); caption = findfont('Times New Roman'); F = lambda c: ImageFont.truetype(caption, c)
NAME = dict(topi='topi', gazelleGrants='Grant’s gazelle', rodent='rodent', opossum='opossum'); W, a, slit, median, H0 = 1950, 420, 12, 60, 470; y = H0 + 16; out = Image.new('RGB', (W, y + 64 + 62 + a), 'white'); out.paste(above.crop((0, 0, W, H0)), (0, 0)); d = ImageDraw.Draw(out); x0 = (W - (4 * a + 2 * slit + median)) // 2
write_out = lambda t, x, y, c, sample='black': d.text((x - d.textlength(t, font=F(c)) / 2, y), t, font=F(c), fill=sample); bright = lambda q: Image.fromarray((255 * (q / 255.) ** .6).round().astype(np.uint8)).resize((a, a), Image.BICUBIC)
for k, n in enumerate('AB'):
    i = next(i for i, r in enumerate(T) if r['group'] == n); x = x0 + k * (2 * a + slit + median); write_out(('(b) Caltech', '(c) Serengeti')[k], x + a + slit / 2, y, 60); name = [NAME[T[i]['species']], NAME[T[i]['pred_wrong']]][::1 if k == 0 else -1]
    for j, v in enumerate(('p15', 'p100')): out.paste(bright(z[f'image_{v}'][i]), (x + j * (a + slit), y + 126)); write_out(f'{("0.15", "1.00")[j]}: {name[j]}', x + j * (a + slit) + a / 2, y + 62, 54, '#b00000' if j != k else 'black')
out.save(O / 'fig1_windows.png', dpi=(600, 600))
