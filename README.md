# UgaritOCR

OCR for **printed Ugaritological transliteration** — Latin script with the
diacritics the field uses (`ḥ ṣ ṭ ḫ ẓ ġ ṯ ś ʿ ʾ`) — and tooling to give a scanned
PDF a text layer that is actually searchable.

It reads type, not tablets. Photographs of cuneiform are not covered by this OCR.

## What it does

**Recognise a page range** into plain text, with two-column reading order and
enough room below each line that under-dots are not shaved off.

**Rebuild a scanned book** so it can be searched: the recognised text goes back
onto the original pages as an invisible layer, and whatever text layer the file
already had is removed first.

**Turn sideways pages the right way up.** Comparative tables are often set at
ninety degrees on an otherwise portrait sheet, and nothing in the file says so.
Read as printed, the segmenter takes the table's columns for lines and the
result is noise -- on a measured page, one stray character where six lines were
printed. Each page is checked and turned when turning it recovers more lines,
and the invisible text is then laid along the printed direction, so selecting a
word follows the line instead of cutting down the column.


## Install

Python 3.11 and [uv](https://docs.astral.sh/uv/), plus Poppler for `pdfinfo`,
`pdftoppm` and `pdfunite`.

```bash
uv sync
```

Then fetch a recognition checkpoint. They are release assets rather than
repository files, being tens of megabytes and versioned independently of the
code:

```bash
uv run python scripts/download_model.py --list
uv run python scripts/download_model.py --into models/
```

The release attaches a `SHA256SUMS`, and a download whose digest does not match
is discarded rather than handed to the recogniser. MCP clients use
`ugaritic_download_model` for the same thing. Private repositories work: the
downloader reuses the `gh` CLI's token, or `UGARITIC_OCR_GITHUB_TOKEN` if set.

## Use

Text out of a page range:

```bash
uv run python scripts/ocr_pdf_range.py BOOK.pdf models/MODEL.mlmodel out/ \
    --first-page 40 --last-page 48
```

A searchable PDF:

```bash
uv run python scripts/ocr_pdf_textlayer.py BOOK.pdf models/MODEL.mlmodel out/
```

Three files come out: `<stem>.ocr.pdf` (the original with its text layer
replaced), `<stem>.ocr.txt`, and `<stem>.ocr-layout.json`.

**Keep that last one.** It records where every word was read, which the PDF does
not preserve. With it, `scripts/rebuild_pdf_textlayer.py` can lay the text down
again — onto a different scan, with a different font — in seconds. Without it the
only way back is to recognise the book again, which takes hours.

A whole book, across worker processes:

```bash
uv run python scripts/ocr_book_parallel.py BOOK.pdf models/MODEL.mlmodel out/ --workers 4
```

Each worker's chunk is self-contained, so rerunning the command skips what
finished and redoes only what failed. Use roughly half the physical core count:
recognition already threads inside a process, so more workers than cores is
slower, not faster.

### Kaggle GPU recognition

Long jobs can run on a private Kaggle GPU without publishing the source PDFs.
The helper uploads them to a private dataset, launches the bundled notebook,
and collects the completed text, layout JSON, and searchable PDF:

```bash
uv run python scripts/kaggle_recognise.py upload BOOK.pdf
uv run python scripts/kaggle_recognise.py launch
uv run python scripts/kaggle_recognise.py collect --wait --into out/
```

Test the remote environment before committing to a whole-book run. A probe
recognises two pages and exits; a bounded benchmark performs one end-to-end
chunk and writes `benchmark-report.json`:

```bash
uv run python scripts/kaggle_recognise.py launch --probe-only
uv run python scripts/kaggle_recognise.py launch --benchmark-pages 50
```

The August 2026 benchmark used the release-v2 checkpoint at 300 DPI. CUDA was
verified with a real tensor operation, and the two-page recognition probe
completed on `cuda:0` before the timed batch began.

| Run | Device and concurrency | Pages | Elapsed | Seconds/page | Pages/hour |
| --- | --- | ---: | ---: | ---: | ---: |
| Bounded lexicon batch | Tesla P100, one process | 50 | 28m 00.7s | 33.6 | 107.1 |
| Full lexicon | CPU, four workers | 502 | 5h 47m 16s | 41.5 | 86.7 |
| Full grammar | CPU, four workers | 1,098 | 8h 57m 24s | 29.4 | 122.6 |

Against the full-lexicon CPU average, the bounded P100 run produced about
1.24 times the throughput and reduced wall time per page by 19%. At that rate,
502 pages would take about 4h 41m, roughly 1h 06m less than the measured CPU
run.

This is a recognition-throughput comparison, not an accuracy evaluation or a
strict hardware benchmark. The GPU result covers the first 50 pages, while the
CPU figures cover complete books; rendering, segmentation, recognition, and
output generation are timed, but setup and the device probe are not. The faster
CPU result on the grammar shows how strongly page density and layout affect the
rate. Use `--benchmark-pages` on a representative sample of a new book before
estimating its full runtime.

## Check the result by extracting it

The text layer is invisible, so the page looking right proves nothing:

```bash
pdftotext out/BOOK.ocr.pdf - | head
```

The failure this catches most often is encoding. A font missing `ḥ`, `ṯ` or `ʿ`
maps them to notdef and the page still looks perfect while a search finds
nothing. A wide-coverage font is picked automatically and `--font` overrides it;
anything it cannot encode is reported as `uncovered_characters` rather than
dropped in silence. Expect the half brackets `⸢ ⸣` to be among them — most fonts
lack those.

## MCP server

The same pipeline over the Model Context Protocol, for Claude Code, Codex and
other MCP clients:

```bash
uv run python -m mcp_server
```

Recognition takes about a minute a page, so the PDF tools return a job id:
`ugaritic_ocr_pdf` and `ugaritic_ocr_pdf_textlayer` queue work,
`ugaritic_job_status` reports progress, `ugaritic_job_result` returns the text.
`ugaritic_ocr_image` handles a single page image directly.
`ugaritic_list_models` shows what is installed; `ugaritic_download_model` fetches
a checkpoint from a GitHub release, verifying it against the release's
`SHA256SUMS` when one is attached.

Input paths are resolved against an allow-list. Set `UGARITIC_OCR_ALLOWED_ROOTS`
to the directories the server may read.

## Skill

`.claude/skills/ugaritic-pdf-ocr/` documents the pipeline for agent use: which
command fits which task, what to check before a long run, and how to verify the
result.

## Licence

MIT. Recognition checkpoints are distributed separately as release assets and
carry their own terms.
