# Test results

## 2011 Uyghur explanatory dictionary, 8 pages

379 lines and 107 headwords. These pages were kept out of the training. Letters only: no spaces, punctuation or sense numbers. The pages were straightened first.

| | original Indra | run5 |
|---|---|---|
| Letters wrong | 0.83% | 0.04% |
| Words wrong | 5.7% | 0.2% |
| Lines fully right | 277 of 379 | 374 of 379 |
| Headwords wrong | 28 of 107 | 0 of 107 |
| Sense numbers, * and ← wrong | 75 of 109 | 3 of 109 |

run5 was trained on other pages of this same book, so these numbers show what training on a book can do for that book.

The language model text included the text of these 8 pages. In an earlier test (run4), leaving the test pages out of it made no difference.

## A history book, 17 pages

The book is دۇنيا ئومۇمىي تارىخى (بۈگۈنكى زامان قىسمى), listed under [Sources](../README.md#sources).

2,906 words of body text, without tables or footnotes. No page of this book was used for training.

| | original Indra | run5 | run5 with the cut-line fix |
|---|---|---|---|
| Words wrong | 75 (2.6%) | 10 (0.3%) | 1 (0.03%) |

The reference text was made from the run5 reading: every place where the programs disagreed was compared with the page image. A mistake that all the programs made in the same way would be missed, so the real numbers can be a little higher.

## What we noticed with uyghur-ocr

We also read the 8 dictionary pages with [uyghur-ocr](https://github.com/WarisWorks/uyghur-ocr), without its spelling step and AI step. It has never seen this dictionary, so its result is best compared with the original Indra, which had not been trained on it either.

- The share of wrong words was almost the same: 5.9% for uyghur-ocr and 5.7% for the original Indra. The original Indra had fewer wrong letters (0.83% and 1.65%).
- uyghur-ocr read the bold headwords much better: 6 of 107 wrong, against 28 for the original Indra.
- The two tools make different mistakes. Reading a page with both and looking at the places where they differ is a good way to find errors.

This was one test on one book, with `uyghur-ocr` as it was in December 2026.

## The cut-line fix (`tools/indra_cutfix.py`)

- History book: words wrong went from 10 to 1.
- The 8 dictionary test pages: no line changed.
- 50 dictionary pages with small stray boxes added on purpose between the lines: no line was changed or lost.
- Two-column pages were tested only on pages made by putting history pages side by side. With a gap of about half a line height, one line was joined across the columns.

## Mixed lines (`tools/indra_mixed.py`)

Tried on 12 pages from three books: a Chinese-Uyghur-English word list with pinyin, a school dictionary glossary and an English-Uyghur dictionary. The model was not trained on any of them.

- On two pages of the word list, checked by eye against the page, 36 of 37 Chinese terms were right.
- English words were mostly right. Pinyin letters were mostly right, but tone marks were often wrong.
- Phonetic spelling in brackets, such as [ə'meiz], and some circled numbers in the English-Uyghur dictionary were often wrong.
- Uyghur-only pages (the 8 dictionary pages, 22 history book pages and 10 pages of the school dictionary): no line changed.
