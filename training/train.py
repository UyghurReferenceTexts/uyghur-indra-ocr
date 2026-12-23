"""Fine-tune Indra's rec_rtl on hand-checked lines.
python train.py --model-dir <original Indra models> --pages <page images> --data dataset.tsv --out <run folder>
Writes <out>/model/ : a full Indra model folder (the base files + the fine-tuned rec_rtl.onnx),
usable with:  indra-ocr page.png --model-dir <out>/model
Also <out>/log.tsv and <out>/test_report.txt (before/after on the held-out pages)."""
import argparse, os, sys, time, shutil, random, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recmodel import load_from_onnx, export_onnx
from data import load_vocab, encode, decode, read_rows, Pages, line_input, batch

def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[len(b)]

VOWELS = set('ۇۈۆو'); MARKS = set('٠١٢٣٤٥٦٧٨٩*←')
def scores(pairs):
    """pairs of (read, gold): character error rate, plus error counts on the marks we care about."""
    e = n = 0; vow = [0, 0]; mk = [0, 0]; exact = 0
    for r, g in pairs:
        e += lev(r, g); n += len(g); exact += r == g
        for S, c in ((VOWELS, vow), (MARKS, mk)):
            gs = [ch for ch in g if ch in S]; rs = [ch for ch in r if ch in S]
            c[0] += len(gs); c[1] += lev(rs, gs)
    return {'CER %': 100 * e / max(n, 1), 'lines exact %': 100 * exact / max(len(pairs), 1),
            'ۇ/ۈ/ۆ/و errors %': 100 * vow[1] / max(vow[0], 1), 'sense/*/← errors %': 100 * mk[1] / max(mk[0], 1)}

def evaluate(m, rows, P, vocab, xs, bs=32):
    m.eval(); pairs = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            rr = rows[i:i + bs]
            x, w = batch([line_input(P.gray(r['page']), box(r), xs) for r in rr])
            lg, L = m(torch.from_numpy(x), torch.from_numpy(w))
            ids = lg.argmax(-1).numpy()
            pairs += [(decode(ids[k, :int(L[k])], vocab), r['label']) for k, r in enumerate(rr)]
    return scores(pairs), pairs

box = lambda r: [float(r[k]) for k in ('x0', 'y0', 'x1', 'y1')]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True); ap.add_argument('--pages', required=True)
    ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=30); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--batch', type=int, default=16); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.threads: torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    vocab, xs = load_vocab(a.model_dir); P = Pages(a.pages)
    rows = read_rows(a.data)
    train = [r for r in rows if r['split'] == 'train' and r['label'].strip()]
    test = [r for r in rows if r['split'] == 'test' and r['label'].strip()]
    for r in train: r['ids'] = encode(r['label'], vocab)
    bad = [r for r in train if not r['ids']]
    if bad: print('skipping %d lines with characters rec_rtl cannot write' % len(bad))
    train = [r for r in train if r['ids']]
    print('train lines %d, test lines %d' % (len(train), len(test)))
    m = load_from_onnx(os.path.join(a.model_dir, 'rec_rtl.onnx'))
    base, base_pairs = evaluate(m, test, P, vocab, xs)
    print('before:', {k: round(v, 2) for k, v in base.items()})
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    log = open(os.path.join(a.out, 'log.tsv'), 'w', encoding='utf-8')
    log.write('epoch\tloss\t' + '\t'.join(base) + '\n'); log.write('0\t\t' + '\t'.join('%.3f' % v for v in base.values()) + '\n')
    best = (base['CER %'], None)
    for ep in range(1, a.epochs + 1):
        m.train(); m.stem_bn.eval()                       # keep the base model's normalisation statistics
        random.shuffle(train); tl = 0.0; t0 = time.time()
        for i in range(0, len(train), a.batch):
            rr = train[i:i + a.batch]
            lines = [line_input(P.gray(r['page']), box(r), xs * random.uniform(0.95, 1.05),
                                jitter=np.array([random.uniform(-.15, .15), random.uniform(-.08, .08),
                                                 random.uniform(-.15, .15), random.uniform(-.08, .08)])) for r in rr]
            x, w = batch(lines)
            x = np.clip(x * random.uniform(0.85, 1.15) + np.random.normal(0, 0.03, x.shape), 0, 1).astype(np.float32)
            lg, L = m(torch.from_numpy(x), torch.from_numpy(w))
            tg = [torch.tensor(r['ids']) for r in rr]
            loss = F.ctc_loss(lg.log_softmax(-1).transpose(0, 1), torch.cat(tg), L,
                              torch.tensor([len(t) for t in tg]), blank=0, zero_infinity=True)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0); opt.step(); sched.step()
            tl += float(loss) * len(rr)
        sc, pairs = evaluate(m, test, P, vocab, xs)
        print('epoch %d  loss %.3f  %s  (%.0fs)' % (ep, tl / len(train), {k: round(v, 2) for k, v in sc.items()}, time.time() - t0))
        log.write('%d\t%.4f\t' % (ep, tl / len(train)) + '\t'.join('%.3f' % v for v in sc.values()) + '\n'); log.flush()
    # Keep the last epoch: picking the best epoch by the test pages would make the test score look better than it is.
    best = (sc['CER %'], a.epochs); best_sc, best_pairs = sc, pairs
    torch.save(m.state_dict(), os.path.join(a.out, 'final.pt'))
    if sc['CER %'] >= base['CER %']:
        print('WARNING: fine-tuned model is not better than the base model on the test pages')
    md = os.path.join(a.out, 'model'); shutil.copytree(a.model_dir, md, dirs_exist_ok=True)
    export_onnx(m, os.path.join(md, 'rec_rtl.onnx'))
    with open(os.path.join(a.out, 'test_report.txt'), 'w', encoding='utf-8') as f:
        f.write('epochs %d (model from the last epoch)\n' % best[1])
        for k in base: f.write('%-22s before %6.2f   after %6.2f\n' % (k, base[k], best_sc[k]))
        f.write('\nLines that changed on the test pages (gold / before / after):\n')
        for (b, g), (n, _) in zip(base_pairs, best_pairs):
            if b != n: f.write('\nGOLD   %s\nBEFORE %s\nAFTER  %s\n' % (g, b, n))
    print(open(os.path.join(a.out, 'test_report.txt'), encoding='utf-8').read().split('\nLines')[0])
    print('model folder:', md)

if __name__ == '__main__':
    main()
