"""Build lm_rtl.npz, the small Uyghur language model that Indra uses while it reads.
python build_lm_rtl.py --text texts.txt --model-dir <model folder> --out lm_rtl.npz
texts.txt: UTF-8, one entry or paragraph per line, in the spelling the model should prefer.
Copy the result into the model folder and set "rtl" under "lm_params" in its meta.json
(run5 uses alpha 0.5, beta 1.5, gate 1.01).
Tokens are the class ids of rec_rtl in the visual order it reads (the same encoding as in training)."""
import argparse, os, re, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_vocab, encode
ap = argparse.ArgumentParser(); ap.add_argument('--text', required=True)
ap.add_argument('--model-dir', required=True); ap.add_argument('--out', required=True)
args = ap.parse_args()
CIRC = {chr(0x2460 + i): i + 1 for i in range(20)}
CIRC.update({chr(0x3251 + i): 21 + i for i in range(15)}); CIRC.update({chr(0x32B1 + i): 36 + i for i in range(15)})
AI = str.maketrans('0123456789', '٠١٢٣٤٥٦٧٨٩')
def to_label(t):
    t = re.sub('[' + ''.join(CIRC) + ']', lambda m: str(CIRC[m.group()]).translate(AI), t)
    return re.sub(r'\s+', ' ', t).strip()
def wrap(t, width=52):
    out, cur = [], ''
    for w in t.split(' '):
        if cur and len(cur) + 1 + len(w) > width: out.append(cur); cur = w
        else: cur = (cur + ' ' + w) if cur else w
    if cur: out.append(cur)
    return out
ORDER, BITS = 5, 11
entries = [t.strip() for t in open(args.text, encoding='utf-8-sig') if t.strip()]
vocab, _ = load_vocab(args.model_dir)
seqs, bad = [], 0
for e in entries:
    for line in wrap(to_label(e)):
        try: ids = [int(i) for i in encode(line, vocab)]
        except Exception: bad += 1; continue
        if ids: seqs.append(ids)
print('lines', len(seqs), 'skipped', bad, 'tokens', sum(map(len, seqs)))
# all (history, token) keys per order, BOS-padded (0), token packed as class+1
pad = ORDER - 1
arr = np.concatenate([np.array([0] * pad + [i + 1 for i in s], np.uint64) for s in seqs])
pos = np.concatenate([np.arange(pad, pad + len(s)) + o for s, o in zip(seqs, np.cumsum([0] + [len(s) + pad for s in seqs[:-1]]))])
b = np.uint64(BITS)
tabs = {}
for n in range(ORDER):
    k = np.zeros(len(pos), np.uint64)
    for j in range(n, -1, -1):
        k = (k << b) | arr[pos - j]
    keys, cnt = np.unique(k, return_counts=True)
    tabs[n] = (keys, cnt.astype(np.float64))
V = 1356
z = {'order': np.array(ORDER), 'vocab_size': np.array(V), 'bits': np.array(BITS)}
keys0, c0 = tabs[0]
p0 = np.log(c0 / c0.sum())
z['k0'] = keys0; z['v0'] = p0.astype(np.float32); z['hk0'] = np.array([0], np.uint64); z['hb0'] = np.array([np.log(1e-4)], np.float32)
prev_keys, prev_p = keys0, p0
MINC = {1: 1, 2: 1, 3: 2, 4: 2}
mask_tok = np.uint64((1 << BITS) - 1)
for n in range(1, ORDER):
    keys, c = tabs[n]
    hist = keys >> b
    uh, inv, ch = np.unique(hist, return_inverse=True, return_counts=False), None, None
    uh, inv = np.unique(hist, return_inverse=True)
    ch = np.bincount(inv, weights=c)                       # c(h)
    n1, n2 = (c == 1).sum(), (c == 2).sum()
    D = n1 / (n1 + 2 * n2) if n1 + n2 else 0.5
    keep = c >= MINC[n]
    p = (c - D) / ch[inv]
    # lower-order prob of the same token: drop oldest history token
    low = keys & np.uint64((1 << (BITS * n)) - 1)
    j = np.searchsorted(prev_keys, low); assert (prev_keys[j] == low).all()
    plow = np.exp(prev_p[j])
    sp = np.bincount(inv, weights=np.where(keep, p, 0.0), minlength=len(uh))
    sl = np.bincount(inv, weights=np.where(keep, plow, 0.0), minlength=len(uh))
    alpha = (1 - sp) / np.maximum(1 - sl, 1e-9)
    hk_keep = np.bincount(inv, weights=keep.astype(float), minlength=len(uh)) > 0
    z['k%d' % n] = keys[keep]; z['v%d' % n] = np.log(p[keep]).astype(np.float32)
    z['hk%d' % n] = uh[hk_keep]; z['hb%d' % n] = np.log(np.maximum(alpha[hk_keep], 1e-12)).astype(np.float32)
    # for the next order's lookup we need every (h,t) of this order (pruned or not) with its full backoff prob
    full = np.where(keep, p, alpha[inv] * plow)
    prev_keys, prev_p = keys, np.log(full)
    print('order', n + 1, 'kept', keep.sum(), 'of', len(keys), 'D=%.3f' % D)
np.savez(args.out, **z)
