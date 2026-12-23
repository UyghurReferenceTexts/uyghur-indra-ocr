"""Read a whole book with Indra, with the cut-line fix, into one text file.

    python indra_book.py "E:\\books\\history" --model-dir run5_lm

Reads every page image in the folder and writes, next to the folder,
    history_indra.txt      one text line per printed line, "===== 0001.png =====" before each page
    history_indra_pages    one small file per page (text, and where each line is on the page)
If it is stopped, run the same command again: pages already read are not read twice.
To read everything again (another model, new images), delete the history_indra_pages folder first.
With --mixed, for word lists that put Uyghur beside Chinese or English, lines are cut where the script
changes. The pieces of one printed row are then written on one line, left to right, with a tab between them,
in history_indra_mixed.txt.
Keep indra_cutfix.py and indra_mixed.py in the same folder as this file.
The model writes circled numbers as Arabic-Indic digits; the text file gets them as ① ② ③ (--digits keeps them as digits).
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import indra_cutfix  # noqa: F401  (switches the cut-line fix on)
import indra_mixed

EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def natural(p):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", p.name)]


def circled(text):
    """The Arabic-Indic numbers that the model writes for circled numbers, as circled numbers (1 to 50)."""
    def one(m):
        n = int(m[0])
        if 1 <= n <= 20:
            return chr(0x2460 + n - 1)
        if 21 <= n <= 35:
            return chr(0x3251 + n - 21)
        if 36 <= n <= 50:
            return chr(0x32B1 + n - 36)
        return m[0]
    return re.sub("[\u0660-\u0669]+", one, text)


def page_lines(f, mixed=False):
    out = []
    for row in f.read_text(encoding="utf-8").splitlines():
        if row.strip():
            page = json.loads(row)
            if page.get("source") == "error":
                raise ValueError(page.get("note") or "error")
            if mixed:
                out += ["\t".join(r) for r in indra_mixed.rows(page["lines"])]
                continue
            out += [ln["text"].strip() for ln in page["lines"] if ln["text"].strip()]
    return out


def main():
    ap = argparse.ArgumentParser(description="Read a folder of page images into one text file.")
    ap.add_argument("folder", type=Path, help="folder with the page images")
    ap.add_argument("--model-dir", required=True, help="model folder, for example run5_lm")
    ap.add_argument("--out", type=Path, help="text file to write (default: <folder>_indra.txt)")
    ap.add_argument("--cores", type=int, default=0, help="processor cores to use (default: all)")
    ap.add_argument("--digits", action="store_true", help="keep circled numbers as Arabic-Indic digits")
    ap.add_argument("--mixed", action="store_true", help="for word lists with Uyghur beside Chinese or English")
    a = ap.parse_args()
    os.environ["INDRA_MIXED"] = "1" if a.mixed else "0"
    if a.mixed and not (Path(a.model_dir) / "rec_cjk.onnx").exists():
        print("Note: rec_cjk.onnx is not in the model folder, so Chinese will not be read.")
    folder = a.folder.resolve()
    images = sorted((p for p in folder.iterdir() if p.suffix.lower() in EXT), key=natural)
    if not images:
        sys.exit("No page images in %s" % folder)
    stems = [p.stem.lower() for p in images]
    twice = sorted({s for s in stems if stems.count(s) > 1})
    if twice:
        sys.exit("Two images have the same name with different endings: %s" % ", ".join(twice[:5]))
    out = a.out or folder.with_name(folder.name + ("_indra_mixed.txt" if a.mixed else "_indra.txt"))
    pages = out.with_name(out.stem + "_pages")
    pages.mkdir(parents=True, exist_ok=True)

    from indra_ocr.cli import main as indra

    def good(p):
        try:
            page_lines(pages / (p.stem + ".jsonl"))
            return True
        except (OSError, ValueError, KeyError):
            return False

    todo = [p for p in images if not good(p)]
    print("%d pages, %d still to read" % (len(images), len(todo)), flush=True)
    for i in range(0, len(todo), 40):
        part = todo[i:i + 40]
        indra([str(p) for p in part] + ["--model-dir", a.model_dir, "--format", "json", "--no-math",
              "--keep-furniture", "--cores", str(a.cores), "--out", str(pages)])
        print("%d of %d read" % (min(i + 40, len(todo)), len(todo)), flush=True)
    missing = [p.name for p in images if not good(p)]
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for p in images:
            f.write("===== %s =====\n" % p.name)
            if p.name not in missing:
                lines = page_lines(pages / (p.stem + ".jsonl"), a.mixed)
                f.write("".join((t if a.digits else circled(t)) + "\n" for t in lines))
            f.write("\n")
    print("Written: %s" % out)
    if missing:
        sys.exit("Not read (%d): %s" % (len(missing), ", ".join(missing)))


if __name__ == "__main__":
    main()
