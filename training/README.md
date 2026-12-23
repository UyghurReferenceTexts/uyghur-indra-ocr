# Fine-tune on your own pages

These scripts train `rec_rtl.onnx`, the part of Indra that reads Arabic-script lines. The line detector and the other readers stay as they are. A normal CPU is enough: 2,300 lines take about 10 to 15 minutes on a 4-core computer.

```
pip install -r training/requirements.txt
python training/train.py --model-dir <original Indra models> --pages <page images> --data dataset.tsv --out runs/run1
python training/eval_pages.py --model-dir runs/run1/model --pages <page images> --data dataset.tsv --show 10
```

`--model-dir` can be the original weights from [Hugging Face](https://huggingface.co/datalab-to/indra-ocr), or `models/run5_lm` to go on from run5. If the folder already has an `lm_rtl.npz`, it is copied along.

## dataset.tsv

UTF-8, separated by tabs, with this first row:

```
page	line	x0	y0	x1	y1	split	label
```

- `page`: image path under `--pages`, without `.png`, for example `my_book/012`
- `line`: any line number. Lines that end in `m` are skipped by `eval_pages.py` (lines the detector missed)
- `x0 y0 x1 y1`: the box of the line in pixels, best taken from Indra's own JSON output
- `split`: `train` or `test`. Keep whole pages for the test, never single lines
- `label`: the line exactly as printed, print errors included. Write circled numbers as Arabic-Indic digits: ① as ١, ⑫ as ١٢

## Language model

`build_lm_rtl.py` builds `lm_rtl.npz` from a plain text file, one entry per line. Use only text in the spelling you want.
