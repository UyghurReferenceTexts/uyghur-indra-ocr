"""Run the whole Indra program (detection, routing, all readers) with a model folder on gold pages
and compare each line with the gold labels. Sense numbers in Indra's output are compared as ١ ٢ ٣.
python eval_pages.py --model-dir <folder> --pages <page images> --data dataset.tsv [--split test]"""
import argparse, json, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import scores
from data import read_rows
ap = argparse.ArgumentParser(); ap.add_argument('--model-dir', required=True); ap.add_argument('--pages', required=True)
ap.add_argument('--data', required=True); ap.add_argument('--split', default='test'); ap.add_argument('--show', type=int, default=0)
a = ap.parse_args()
rows = [r for r in read_rows(a.data) if r['split'] == a.split and not r['line'].endswith('m')]
pages = sorted({r['page'] for r in rows}); out = tempfile.mkdtemp()
subprocess.run([sys.executable, '-m', 'indra_ocr'] + ['%s/%s.png' % (a.pages, p) for p in pages] +
               ['--model-dir', a.model_dir, '--format', 'json', '--no-math', '--keep-furniture', '--out', out], check=True)
pairs = []
for p in pages:
    d = json.loads(open('%s/%s.jsonl' % (out, os.path.basename(p)), encoding='utf-8').readline())
    lines = [(l['box'], l['text'].strip()) for l in d['lines']]
    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
        return ix * iy / u if u else 0
    for r in [r for r in rows if r['page'] == p]:
        gb = [float(r[k]) for k in ('x0', 'y0', 'x1', 'y1')]
        bx, t = max(lines, key=lambda l: iou(l[0], gb))
        pairs.append((t if iou(bx, gb) > 0.5 else '', r['label']))
print({k: round(v, 2) for k, v in scores(pairs).items()})
for t, g in [x for x in pairs if x[0] != x[1]][:a.show]: print('GOLD', g, '\nREAD', t, '\n')
