# uyghur-indra-ocr

OCR model for printed Uyghur (ئۇيغۇر script), fine-tuned from Datalab's [Indra OCR](https://github.com/datalab-to/indra) on hand-checked dictionary pages. Runs offline on an ordinary CPU.

[![DOI](https://zenodo.org/badge/1508086993.svg)](https://doi.org/10.5281/zenodo.25554930)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/UyghurReferenceTexts/uyghur-indra-ocr)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0004--4633--0408-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0004-4633-0408)
[![Model licence: OpenRAIL-M (modified)](https://img.shields.io/badge/Model%20licence-OpenRAIL--M%20%28modified%29-blue.svg)](models/run5_lm/MODEL_LICENSE)
[![Code licence: Apache 2.0](https://img.shields.io/badge/Code%20licence-Apache%202.0-lightgrey.svg)](LICENSE)

<!-- Switch this on when the repo is in Software Heritage.
[![SWH](https://archive.softwareheritage.org/badge/origin/https://github.com/UyghurReferenceTexts/uyghur-indra-ocr/)](https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/UyghurReferenceTexts/uyghur-indra-ocr)
-->

<p align="center">
  <img src="docs/images/indra_uyghurche.png"
       alt="Diagram, in Uyghur: 60 pages of the 2011 explanatory dictionary, each line checked by hand against the page, are used to train Indra, which then reads whole books offline on an ordinary computer. On 8 test pages, letters read wrong fell from 0.83% to 0.04%, and headwords read wrong fell from 28 to 0 of 107."
       width="100%">
</p>

This is an independent project. It is not made or endorsed by Datalab.

## Results

Letters only: spaces, punctuation and sense numbers are not counted. None of these pages were used for training. Details are in [docs/results.md](docs/results.md).

| | original Indra 1.3.1 | run5 |
|---|---|---|
| 2011 Uyghur explanatory dictionary, 8 pages: letters wrong | 0.83% | **0.04%** |
| Same pages: headwords wrong | 28 of 107 | **0 of 107** |
| Same pages: sense numbers, * and ← wrong | 75 of 109 | **3 of 109** |
| A history book, 17 pages: words wrong | 2.6% | **0.3%** (0.03% with the cut-line fix) |

The dictionary score is for the book the model was trained on. The history book shows what to expect on another cleanly printed book. Other fonts and poor scans have not been measured.

## Quick start

You need Python 3.10 or newer.

```
git clone https://github.com/UyghurReferenceTexts/uyghur-indra-ocr
cd uyghur-indra-ocr
pip install -r requirements.txt
python tools/indra_book.py path/to/page_images --model-dir models/run5_lm
```

This reads every page image in the folder and writes `page_images_indra.txt` next to it: one text line per printed line, with `===== 0001.png =====` before each page. If it stops, run the same command again and it continues.

For word lists and glossaries that put Uyghur beside Chinese or English, add `--mixed`:

```
python tools/indra_book.py path/to/page_images --model-dir models/run5_lm --mixed
```

Lines are then cut where the script changes, so that each piece goes to the right reader. The pieces of one printed row are written on one line with a tab between them, so the text opens as columns in a spreadsheet.

If the scan is curved near the spine, straighten the pages first:

```
python tools/straighten.py path/to/page_images path/to/straight_pages
```

The model folder also works with the normal Indra command, without the cut-line fix:

```
indra-ocr page.png --model-dir models/run5_lm --format text --no-math
```

## What is here

| Folder | Contents |
|---|---|
| `models/run5_lm` | The model. [Its README](models/run5_lm/README.md) says which files differ from the original. |
| `tools` | `indra_book.py` reads a whole book. `indra_cutfix.py` repairs lines that Indra cuts in two when they are stretched wide. `indra_mixed.py` cuts lines where Uyghur meets Chinese or English. `straighten.py` straightens curved pages. |
| `training` | Scripts to fine-tune the line reader on your own pages. See [training/README.md](training/README.md). |
| `docs` | Test results and how they were measured. |

## Good to know

- **Circled numbers.** The model writes ① ② ③ as ١ ٢ ٣, because the original model has no circled numbers. `indra_book.py` turns them back into ① ② ③. The normal `indra-ocr` command does not.
- **Spelling.** The small language model was built from post-2009 spelling only. On older books it can lean towards the newer spelling.
- **Text as printed.** The model was trained to copy the page, including print errors.
- **Weak spots.** Latin words and formulas inside Uyghur sentences, pinyin tone marks, phonetic spelling in brackets, Chinese without `--mixed`, spaces around hyphens, and the length of dashes.
- **Page images** and line labels used for training are not included, because the books are under copyright.

## Licence

- **Model files** (`models/`): Datalab's modified AI Pubs OpenRAIL-M licence, in [models/run5_lm/MODEL_LICENSE](models/run5_lm/MODEL_LICENSE). Anyone who uses or shares the model must follow it, including the use restrictions in its Attachment A. It limits commercial use by larger companies and by competitors of Datalab. It also has terms on the text the model produces (sections 6 to 8). The licence text has the details.
- **Scripts** (`tools/`, `training/`): Apache License 2.0, in [LICENSE](LICENSE).

## Sources

Listing here is bibliographic acknowledgment only. It implies no endorsement of this project by the authors, editors or publishers.

1. **ھازىرقى زامان ئۇيغۇر تىلىنىڭ ئىزاھلىق لۇغىتى (قىسقارتىلمىسى)** — Sh.U.A.R. Milletler Til-Yéziq Xizmiti Komitéti. Shinjang Xelq Neshriyati, Ürümchi, 2011. ISBN 978-7-228-13933-0. *Training and test pages. Our own digitized text of it was also used for the language model.*
2. **ھازىرقى زامان ئۇيغۇر ئەدەبىي تىلىنىڭ ئىملا لۇغىتى** — Mirsultan Osmanof et al. Shinjang Xelq Neshriyati, Ürümchi, 2009. ISBN 978-7-228-12817-4. *Our own digitized text of it was used for the language model.*
3. **دۇنيا ئومۇمىي تارىخى (بۈگۈنكى زامان قىسمى) (1–2)** — compiled by Shu Tianxin and Liang Jiming, translated by Xaliq Awut, Jume Niyaz and Roshengül Tursun. Shinjang Xelq Neshriyati, Ürümchi, 2011. ISBN 978-7-228-14234-7. *17 test pages, not used for training.*

## Related work on Uyghur OCR

This project is a friendly exchange of findings. It stands beside the work of others and learns from it.

- [Indra OCR](https://huggingface.co/datalab-to/indra-ocr) by Datalab: the model that run5 started from. The code is on [GitHub](https://github.com/datalab-to/indra).
- [uyghur-ocr](https://github.com/WarisWorks/uyghur-ocr) by WarisWorks: free Uyghur OCR that runs in the browser, with a word-by-word editor, spelling help and export to Word and PDF. You can try it at [ocr.idirak.com](https://ocr.idirak.com).
- [UyghurOCR](https://github.com/gheyret/UyghurOCR) and [tessdata_uyghur](https://github.com/gheyret/tessdata_uyghur) by gheyret: a Uyghur model for [Tesseract](https://github.com/tesseract-ocr/tesseract), with the files used to train it. uyghur-ocr builds on it too.

What we noticed while reading the same dictionary pages with different tools is in [docs/results.md](docs/results.md).

## Related projects

- [uyghur-headword-lists](https://github.com/UyghurReferenceTexts/uyghur-headword-lists): headword lists from three printed Uyghur dictionaries.
- [uyghur-normalizer](https://github.com/UyghurReferenceTexts/uyghur-normalizer): brings older spelling to the 2009 standard.

## Citation

See [CITATION.cff](CITATION.cff), or cite the DOI: [10.5281/zenodo.25554930](https://doi.org/10.5281/zenodo.25554930). It always leads to the newest version.

## Credits

- [Indra OCR](https://github.com/datalab-to/indra) and its [original weights](https://huggingface.co/datalab-to/indra-ocr) by [Datalab](https://www.datalab.to).
- Thank you to gheyret and WarisWorks for their open work on Uyghur OCR.
- Dictionary pages checked by hand by [UyghurReferenceTexts](https://github.com/UyghurReferenceTexts).
