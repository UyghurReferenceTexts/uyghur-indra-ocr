# run5_lm

Fine-tuned from the Indra OCR weights v1.2.0 by Datalab (https://huggingface.co/datalab-to/indra-ocr), for `indra-ocr` 1.3.1.
The files are under Datalab's modified OpenRAIL-M licence: see `MODEL_LICENSE`.

## Changed files (2026-12-22)

| File | Change |
|---|---|
| `rec_rtl.onnx` | **Changed.** The reader for Arabic-script lines, trained further on 4,078 line images from 60 pages of the 2011 Uyghur explanatory dictionary (30 epochs). |
| `lm_rtl.npz` | **New.** A small language model of letter sequences (up to 5 letters), built from our own digitized text of the 2009 spelling dictionary and the 2011 explanatory dictionary. |
| `meta.json` | **Changed.** Settings for `lm_rtl.npz` were added under `lm_params`. |
| `log.tsv` | **New.** Test scores after each training epoch, for the line reader alone. |

All other model files are the original ones, unchanged. To make the folder complete, they are included here. One of them, `rec_cjk.onnx`, is Indra's own reader for Chinese lines.

Some training lines appear twice, once from the page as scanned and once from the straightened page.
