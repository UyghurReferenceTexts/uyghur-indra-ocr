"""Indra OCR with a fix for cut lines.

Indra finds the text lines first and reads them afterwards. When a line is stretched wide to fill the
column, it sometimes ends a box in the middle of a joined word, or puts one line into two boxes, and the
letters at the cut are lost. This script checks the ink at both ends of every box. If a letter
runs on past the end, the box is made longer. Boxes that then meet on one line become one box.

Use it exactly like indra-ocr, with the same options:
    python indra_cutfix.py page1.png page2.png --model-dir run5_lm --format json --out result
Or, in a Python script that already uses Indra, add this line at the top:
    import indra_cutfix
Set INDRA_CUTFIX=0 to switch the fix off. No model file and no Indra file is changed.
Made for and tested with indra-ocr 1.3.1. Version 3 (2026-12-23).
"""
import os
import cv2
import numpy as np
from indra_ocr import pipeline

STICKS_OUT = 0.25   # a letter must run past the end of the box by this much (in line heights)
REACH = 8.0         # how far outside a box to look (in line heights)
MEET = 0.45         # two boxes meet when the space between them is smaller than this (in line heights)


def _same_row(a, b):
    ha, hb = a[3] - a[1], b[3] - b[1]
    ov = min(a[3], b[3]) - max(a[1], b[1])
    apart = abs((a[1] + a[3]) - (b[1] + b[3])) / 2
    return ov > 0.6 * min(ha, hb) and max(ha, hb) < 1.8 * min(ha, hb) and apart < 0.3 * max(ha, hb)


def _join(a, c):
    """One box over a and c. The wider box sets the height, so that a small piece that sits
    a little higher or lower cannot make the box reach into the line above or below."""
    wide, other = (a, c) if a[2] - a[0] >= c[2] - c[0] else (c, a)
    m = np.array(wide, np.float32).copy()
    m[0], m[2] = min(a[0], c[0]), max(a[2], c[2])
    if len(m) > 4:
        m[4] = max(a[4], c[4])
    return m


def _gutter(ink, boxes, b, xa, xb):
    """True when a white strip between two text columns lies between xa and xb beside box b.
    Lines of different columns must never be joined."""
    H, W = ink.shape
    y0, y1 = float(b[1]), float(b[3])
    h = y1 - y0
    xa, xb = max(0, int(xa)), min(W, int(np.ceil(xb)))
    if xb - xa < 0.25 * h:
        return False
    ya, yb = max(0, int(y0 - 6 * h)), min(H, int(y1 + 6 * h))
    own = ink[max(0, int(y0)):min(H, int(np.ceil(y1))), xa:xb].any(axis=0)
    white = (ink[ya:yb, xa:xb].mean(axis=0) < 0.02) & ~own
    near = [c for c in boxes if ya < (c[1] + c[3]) / 2 < yb and c[2] - c[0] > 2 * h]
    start = None
    for i, w in enumerate(list(white) + [False]):
        if w and start is None:
            start = i
        elif not w and start is not None:
            if i - start >= 0.25 * h:
                x = xa + (start + i) / 2
                left = sum((c[0] + c[2]) / 2 < x and c[2] < x + h for c in near)
                right = sum((c[0] + c[2]) / 2 > x and c[0] > x - h for c in near)
                if left >= 3 and right >= 3:
                    return True
            start = None
    return False


def _grow(ink, b, boxes):
    """Box b made longer where a letter is cut by its left or right end. Returns (box, grew on left, grew on right)."""
    H, W = ink.shape
    x0, y0, x1, y1 = (float(v) for v in b[:4])
    h = y1 - y0
    if h < 6 or x1 - x0 < 0.3 * h:
        return b, False, False
    r0, r1 = max(0, int(y0)), min(H, int(np.ceil(y1)))
    left = right = False
    for side in (0, 1):
        edge = x1 if side else x0
        a, z = max(0, int(edge - REACH * h)), min(W, int(edge + REACH * h))
        if z - a < 2 or r1 - r0 < 2:
            continue
        n, _, st, _ = cv2.connectedComponentsWithStats(ink[r0:r1, a:z], connectivity=8)
        for cx, cy, cw, ch, area in st[1:n]:
            l, r = a + cx, a + cx + cw
            if ch < 0.15 * h or cw < 0.2 * h:            # a rule, an underline, a table line, a speck
                continue
            if side and l < edge - 0.05 * h and r > edge + STICKS_OUT * h:
                if not _gutter(ink, boxes, b, edge - 1.5 * h, r + 0.5 * h):
                    x1, right = max(x1, r + 0.08 * h), True
            if not side and r > edge + 0.05 * h and l < edge - STICKS_OUT * h:
                if not _gutter(ink, boxes, b, l - 0.5 * h, edge + 1.5 * h):
                    x0, left = min(x0, l - 0.08 * h), True
    out = np.array(b, np.float32).copy()
    out[0], out[2] = max(0, x0), min(W, x1)
    return out, left, right


def fix_boxes(gray, boxes):
    """Boxes [N, 5] (x0, y0, x1, y1, score) of one page, repaired."""
    if len(boxes) == 0:
        return boxes
    t, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (gray <= t).astype(np.uint8)
    B = []
    for b in boxes:
        g, l, r = _grow(ink, b, boxes)
        B.append([g, l, r])
    again = True
    while again:
        again = False
        for i in range(len(B)):
            for j in range(len(B)):
                if i == j or B[i] is None or B[j] is None:
                    continue
                a, c = B[i][0], B[j][0]                    # a is the box on the left
                if a[0] + a[2] > c[0] + c[2] or not _same_row(a, c):
                    continue
                h = min(a[3] - a[1], c[3] - c[1])
                gap = c[0] - a[2]
                if gap < -0.15 * h or (gap < MEET * h and (B[i][2] or B[j][1])):
                    if _gutter(ink, boxes, a, min(a[2], c[0]) - 1.5 * h, max(a[2], c[0]) + 1.5 * h):
                        continue
                    B[i] = [_join(a, c), B[i][1] or B[j][1], B[i][2] or B[j][2]]
                    B[j] = None
                    again = True
    return np.array([x[0] for x in B if x is not None], np.float32)


if os.environ.get("INDRA_CUTFIX", "1") != "0" and not getattr(pipeline.OrtOCR, "_cutfix", False):
    _detect = pipeline.OrtOCR.detect

    def detect(self, gray):
        boxes = _detect(self, gray)
        try:
            return fix_boxes(gray, boxes)
        except Exception as e:  # never lose a page because of the fix
            import sys
            print("indra_cutfix: page left as it was (%s)" % e, file=sys.stderr)
            return boxes

    pipeline.OrtOCR.detect = detect
    pipeline.OrtOCR._cutfix = True

if __name__ == "__main__":
    import sys
    from indra_ocr.cli import main
    sys.exit(main())
