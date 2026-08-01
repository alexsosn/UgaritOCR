---
name: ugaritic-pdf-ocr
description: Read printed Ugaritological transliteration out of PDFs with a Kraken model, and rebuild a scanned PDF so its text layer is searchable. Covers page-range rendering, baseline segmentation with extra room for under-diacritics, two-column reading order, plain-text output, and replacing a wrong text layer without touching the page images. Use for grammars, dictionaries, indexes and editions where characters such as ḥ, ṣ, ṭ, ḫ, ẓ, ġ, ṯ, ʿ and ʾ must survive.
---

# Ugaritic PDF OCR

Use this repository's scripts rather than rebuilding the pipeline. Take every
path from the request or from the repository; never hard-code a machine-specific
location.

The model reads **printed transliteration in Latin script**. Pointing it at
photographs of cuneiform tablets produces nonsense.

## Prefer the MCP server when it is configured

The server exposes the same pipeline with job control: `ugaritic_ocr_pdf` queues
a page range and returns a handle, `ugaritic_job_status` reports progress,
`ugaritic_job_result` returns the text, and `ugaritic_ocr_pdf_textlayer` writes a
searchable PDF. Recognition runs around a page per minute, so a long range is
queued rather than made to outlive a client timeout.

`ugaritic_list_models` shows which checkpoints are present and which is the
default; `ugaritic_download_model` fetches one from a release when none is local.

Fall back to the command line when the server is not configured, or when you
want the QA overlay, which the server does not produce.

## Two jobs, two commands

**Text from a page range.** `scripts/ocr_pdf_range.py` renders, segments,
recognises, and writes per-page text plus one combined file.

```bash
uv run python scripts/ocr_pdf_range.py BOOK.pdf models/MODEL.mlmodel OUT/ \
    --first-page 40 --last-page 48 --dpi 350 --bottom-padding 12 --device cpu
```

**A searchable book.** `scripts/ocr_pdf_textlayer.py` recognises, then puts the
text back onto the original pages.

```bash
uv run python scripts/ocr_pdf_textlayer.py BOOK.pdf models/MODEL.mlmodel OUT/
```

It writes three things: `<stem>.ocr.pdf`, the original file with its old text
layer replaced; `<stem>.ocr.txt`, the same text with pages separated by the form
feed `pdftotext` uses; and `<stem>.ocr-layout.json`, the measured geometry.

**Keep the layout file.** It records where every word was read, so the PDF can be
rebuilt later — different font, different pages — in seconds.
`scripts/rebuild_pdf_textlayer.py` does that and prefers the sidecar when it is
present. Without it, recognition has to run again, which costs hours.

**A whole book.** `scripts/ocr_book_parallel.py` splits the pages across worker
processes and merges the results. Each worker's output stands alone, so a rerun
skips what finished and redoes only what failed. Use about half the physical core
count: recognition already threads inside one process, so more workers than cores
makes it slower rather than faster.

## Verify by extracting, never by looking

The text layer is invisible. A page that looks perfect proves nothing about what
a search will find, because a wrong encoding is invisible too.

```bash
pdftotext OUT/BOOK.ocr.pdf - | head
```

Three failures this catches, none of which show on screen:

* **Characters the font cannot encode.** The layer still has to be *encoded*, and
  a font without `ḥ`, `ṯ` or `ʿ` maps them to notdef. A wide-coverage font is
  chosen automatically; `--font` overrides it. Anything uncovered is listed in the
  report as `uncovered_characters` and printed as a warning — read it, because
  common wide fonts lack the half brackets `⸢ ⸣` used for damaged signs.
* **Two text layers at once.** If the original's text is not removed, every search
  matches both, the wrong one included.
* **Text that drifts off its line.** Compare a few word positions, not only the
  characters.

## Before a long run

1. Resolve the PDF, page range, model and output directory. Distinguish PDF page
   numbers from printed folios by rendering one page and reading the number on it;
   the two rarely agree.
2. Use `uv` with Python 3.11, and `uv sync` when the environment is stale.
3. Require Poppler: `pdfinfo`, `pdftoppm`, `pdfunite`. Check the page count with
   `pdfinfo` before rendering.
4. Do not order checkpoints by name. Names come from different runs, so a trailing
   number means something only within one series, and anything not prefixed
   `ugaritic_` is a transfer-learning base rather than a usable model.
5. Default to CPU. Use CUDA when verified. Use MPS only after a model load and one
   page of recognition actually succeed — `torch.backends.mps.is_available()` on
   its own is not enough.
6. Prove one dense page end to end before starting a long range, and read the QA
   overlay: red is the original line boundary, blue the padded one, green the
   baseline. Under-dots must sit inside blue without swallowing the next line.

## Settings that matter

- Render grayscale at 300–350 DPI. Going lower costs accuracy for very little
  time, because segmentation dominates the cost and barely depends on resolution.
- Use baseline segmentation, never bbox segmentation with a baseline model.
- Extrude line polygons downward about 12 pixels so under-diacritics survive the
  crop.
- Write output under `artifacts/`, and do not commit PDFs, renders, OCR output or
  models.
