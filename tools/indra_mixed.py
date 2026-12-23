"""Indra OCR for lines that mix Uyghur with Chinese, English or pinyin (word lists, glossaries).

Indra has one reader for Arabic script, one for Chinese and one for Latin letters. It gives a whole
line to one of them, so the other scripts on that line are lost or misread. This script cuts a line at
the space where the script changes, and Indra then reads each piece with the right reader.
Lines that Indra reads with confidence as Uyghur only are left as they are.

Use it exactly like indra-ocr, with the same options:
    python indra_mixed.py page.png --model-dir run5_lm --format json --out result
For a whole folder: python indra_book.py <folder> --model-dir run5_lm --mixed
The model folder needs rec_cjk.onnx. The cut-line fix (indra_cutfix.py) is switched on as well.
Made for and tested with indra-ocr 1.3.1.
"""
import os
import re
import numpy as np
import indra_cutfix  # noqa: F401  (switches the cut-line fix on)
from indra_ocr import pipeline

SPACE = 0.45        # a line can be cut at a blank space at least this wide (in line heights)
SPACE_CHINESE = 0.12  # the same, between Chinese characters and the pinyin after them
SURE = 0.95         # a line read below this confidence is looked at even if it seems to be Uyghur only
SURE_PIECE = 0.85   # a piece read below this confidence does not count as another script
JOIN = 3.0          # Uyghur pieces closer than this on one row are one text (in line heights)

ARABIC = re.compile("[\u0600-\u065f\u066a-\u06ff\ufb50-\ufdff\ufe70-\ufeff]")
LATIN = re.compile("[A-Za-z\u00c0-\u02ff\u1e00-\u1eff]")
UYGHUR = re.compile("[\u0600-\u06ff]")   # letters and the digits that stand for circled numbers
CHINESE = re.compile("[\u3400-\u9fff]")


def _spaces(gray, box, least):
    """Blank spaces inside a box, as (left, right) in page pixels."""
    x0, y0, x1, y1 = (int(round(v)) for v in box[:4])
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    lo, hi = np.percentile(crop, [1, 90])
    ink = (crop < (float(lo) + float(hi)) / 2).any(0)
    out, start = [], None
    for i, on in enumerate(ink):
        if not on and start is None:
            start = i
        elif on and start is not None:
            if start > 0 and i - start >= least * (y1 - y0):
                out.append((x0 + start, x0 + i))
            start = None
    return out


def _script(text, conf):
    a, c, n = (len(r.findall(text)) for r in (ARABIC, CHINESE, LATIN))
    if conf < SURE_PIECE:
        return None
    if c:
        return "chinese"
    if a >= 2 and a >= n:
        return "arabic"
    return "latin" if n >= 2 and n > a else None


def _cut(box, spaces):
    edges = [box[0]] + [x for s in spaces for x in s] + [box[2]]
    out = []
    for i in range(0, len(edges), 2):
        piece = box.copy()
        piece[0], piece[2] = edges[i], edges[i + 1]
        out.append(piece)
    return out


def _fill(scripts, spaces):
    """Pieces without a clear script (numbers, brackets) go with the nearer neighbour."""
    s = list(scripts)
    while None in s and any(s):
        best = None
        for i, v in enumerate(s):
            if v is None:
                for j, sp in ((i - 1, i - 1), (i + 1, i)):
                    if 0 <= j < len(s) and s[j]:
                        w = spaces[sp][1] - spaces[sp][0]
                        if best is None or w < best[0]:
                            best = (w, i, s[j])
        s[best[1]] = best[2]
    return s


def _pinyin_space(gray, box, tokens):
    """The space between Chinese characters and the pinyin or English beside them: (space, left, right)."""
    chars = [(x, ch) for ch, x in tokens if isinstance(ch, str)]
    zh = [x for x, ch in chars if CHINESE.match(ch)]
    la = [x for x, ch in chars if LATIN.match(ch)]
    if not zh or len(la) < 2:
        return None
    if max(zh) < min(la):
        a, b, names = max(zh), min(la), ("chinese", "latin")
    elif max(la) < min(zh):
        a, b, names = max(la), min(zh), ("latin", "chinese")
    else:
        return None
    near = [s for s in _spaces(gray, box, SPACE_CHINESE) if a < (s[0] + s[1]) / 2 < b]
    return (max(near, key=lambda s: s[1] - s[0]),) + names if near else None


def _cut_pinyin(gray, box, tokens):
    found = _pinyin_space(gray, box, tokens)
    return _cut(box, [found[0]]) if found else [box]


def split_boxes(ocr, gray, boxes):
    if not len(boxes):
        return boxes
    out, todo = [], []
    for box, (text, conf, tokens) in zip(boxes, ocr.recognize(gray, boxes)):
        mixed = LATIN.search(text) or CHINESE.search(text) or conf < SURE
        spaces = _spaces(gray, box, SPACE) if mixed else []
        if spaces:
            todo.append((box, spaces))
        elif mixed:
            out += _cut_pinyin(gray, box, tokens)
        else:
            out.append(box)
    pieces = [p for box, spaces in todo for p in _cut(box, spaces)]
    changed = []
    if pieces:
        read = ocr.recognize(gray, np.array(pieces, np.float32))
        k = 0
        for box, spaces in todo:
            scripts, cuts = [], []
            for i in range(len(spaces) + 1):
                text, conf, tokens = read[k]
                found = _pinyin_space(gray, pieces[k], tokens) if conf >= SURE_PIECE else None
                if found:
                    scripts += found[1:]
                    cuts.append(found[0])
                else:
                    scripts.append(_script(text, conf))
                cuts += spaces[i:i + 1]
                k += 1
            scripts = _fill(scripts, cuts)
            changed += _cut(box, [c for i, c in enumerate(cuts) if scripts[i] != scripts[i + 1]])
    if changed:
        for box, (_, _, tokens) in zip(changed, ocr.recognize(gray, np.array(changed, np.float32))):
            out += _cut_pinyin(gray, box, tokens)
    return np.array(out, np.float32)


def rows(lines):
    """Indra's lines as printed rows: each row is its pieces from left to right.
    Uyghur pieces that stand next to each other are one text again, read from right to left."""
    out = []
    for ln in sorted((x for x in lines if x["text"].strip()), key=lambda x: x["box"][1] + x["box"][3]):
        top, bottom = ln["box"][1], ln["box"][3]
        mid = (top + bottom) / 2
        if out and abs(mid - out[-1][0]) < 0.45 * min(bottom - top, out[-1][1]):
            out[-1][2].append(ln)
        else:
            out.append((mid, bottom - top, [ln]))
    texts = []
    for _, height, row in out:
        cells = []
        for ln in sorted(row, key=lambda x: x["box"][0]):
            text, uyghur = ln["text"].strip(), bool(UYGHUR.search(ln["text"]))
            if cells and uyghur and cells[-1][1] and ln["box"][0] - cells[-1][2] < JOIN * height:
                cells[-1] = [text + " " + cells[-1][0], True, ln["box"][2]]
            else:
                cells.append([text, uyghur, ln["box"][2]])
        texts.append([c[0] for c in cells])
    return texts


if not getattr(pipeline.OrtOCR, "_mixed", False):
    _detect = pipeline.OrtOCR.detect

    def detect(self, gray):
        boxes = _detect(self, gray)
        if os.environ.get("INDRA_MIXED") != "1":
            return boxes
        try:
            return split_boxes(self, gray, boxes)
        except Exception as e:  # never lose a page because of this step
            import sys
            print("indra_mixed: page left as it was (%s)" % e, file=sys.stderr)
            return boxes

    pipeline.OrtOCR.detect = detect
    pipeline.OrtOCR._mixed = True

if __name__ == "__main__":
    import sys
    from indra_ocr.cli import main
    os.environ["INDRA_MIXED"] = "1"
    sys.exit(main())
