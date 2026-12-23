"""Line images and labels, prepared exactly the way Indra prepares a line for rec_rtl."""
import csv, json, numpy as np
from PIL import Image
from indra_ocr.rec_preproc import crop_line, widen, pad_batch
from indra_ocr.vocab import Vocab
from indra_ocr.rtl import flip, normalize as rtl_normalize

def load_vocab(model_dir):
    m = json.load(open('%s/meta.json' % model_dir, encoding='utf-8'))
    return Vocab.from_json(m['vocab_rtl']), float(m.get('rec_xscale_rtl', 1.0))

def encode(text, vocab):
    """Logical-order label -> class ids in the visual order rec_rtl reads."""
    t = vocab.normalize(rtl_normalize(text))
    return vocab.encode(flip(t, base_rtl=True))

def decode(ids, vocab):
    """Greedy CTC ids -> logical-order text, as Indra writes it."""
    out, prev = [], 0
    for i in ids:
        if i != prev and i != 0: out.append(int(i))
        prev = i
    return flip(vocab.decode(out), base_rtl=True)

def read_rows(tsv):
    return list(csv.DictReader(open(tsv, encoding='utf-8'), delimiter='\t'))

class Pages:
    def __init__(self, page_dir): self.dir, self.cache = page_dir, {}
    def gray(self, page):
        if page not in self.cache:
            self.cache[page] = np.array(Image.open('%s/%s.png' % (self.dir, page)).convert('L'))
        return self.cache[page]

def line_input(gray, box, xscale, jitter=None):
    box = np.array(box, np.float64)
    if jitter is not None:                      # small box jitter for augmentation
        h = box[3] - box[1]; box = box + jitter * h
    return widen([crop_line(gray, box, 32)], xscale)[0]

def batch(lines):
    x, w = pad_batch(lines)
    return x, w
