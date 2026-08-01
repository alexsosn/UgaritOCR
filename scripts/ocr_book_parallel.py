#!/usr/bin/env python3
"""Re-OCR a whole book by splitting it across worker processes.

One process leaves the machine's cores half idle -- measured on this pipeline,
four workers turn 44 s per page into 26 s. The gain is well short of fourfold
because torch already threads inside a single process, so more workers than
physical cores makes it worse, not better.

Each worker owns a contiguous page range and writes a complete, self-contained
pair of outputs. That is what makes a failure cheap: rerunning the command skips
the chunks that already finished and redoes only the one that died, instead of
starting an eight-hour job again.

    uv run python scripts/ocr_book_parallel.py BOOK.pdf models/M.mlmodel OUT/ --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEXTLAYER = PROJECT_ROOT / "scripts" / "ocr_pdf_textlayer.py"


def page_count(pdf: Path) -> int:
    output = subprocess.run(["pdfinfo", str(pdf)], check=True,
                            capture_output=True, text=True).stdout
    for line in output.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":", 1)[1])
    raise RuntimeError(f"pdfinfo reported no page count for {pdf}")


def chunks(first: int, last: int, workers: int) -> list[tuple[int, int]]:
    total = last - first + 1
    size, remainder = divmod(total, workers)
    ranges, start = [], first
    for index in range(workers):
        length = size + (1 if index < remainder else 0)
        if length:
            ranges.append((start, start + length - 1))
            start += length
    return ranges


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--first-page", type=int, default=1)
    parser.add_argument("--last-page", type=int)
    parser.add_argument("--threads-per-worker", type=int, default=2,
                        help="OMP threads each worker may use. workers x threads "
                             "should not exceed the physical core count.")
    args = parser.parse_args()

    for tool in ("pdfinfo", "pdftoppm", "pdfunite"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} is required but was not found on PATH")

    last = args.last_page or page_count(args.pdf)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ranges = chunks(args.first_page, last, args.workers)
    print(f"{last - args.first_page + 1} pages over {len(ranges)} workers: "
          f"{', '.join(f'{a}-{b}' for a, b in ranges)}", flush=True)

    started = time.time()
    running = []
    for first, final in ranges:
        chunk_dir = out / f"chunk-{first:05d}-{final:05d}"
        marker = chunk_dir / f"{args.pdf.stem}.ocr.json"
        if marker.is_file():
            print(f"  [{first}-{final}] already done, skipping", flush=True)
            continue
        chunk_dir.mkdir(parents=True, exist_ok=True)
        environment = {
            "OMP_NUM_THREADS": str(args.threads_per_worker),
            "MKL_NUM_THREADS": str(args.threads_per_worker),
        }
        process = subprocess.Popen(
            [sys.executable, str(TEXTLAYER), str(args.pdf), str(args.model), str(chunk_dir),
             "--first-page", str(first), "--last-page", str(final),
             "--dpi", str(args.dpi), "--device", "cpu"],
            stdout=(chunk_dir.parent / f"chunk-{first:05d}-{final:05d}.log").open("w"),
            stderr=subprocess.STDOUT,
            env={**os.environ, **environment},
        )
        running.append((first, final, process))
        print(f"  [{first}-{final}] started, pid {process.pid}", flush=True)

    failed = []
    for first, final, process in running:
        if process.wait() != 0:
            failed.append((first, final, process.returncode))
            print(f"  [{first}-{final}] FAILED with {process.returncode}", flush=True)
        else:
            print(f"  [{first}-{final}] done at {(time.time()-started)/60:.0f} min", flush=True)
    if failed:
        raise SystemExit(
            f"{len(failed)} chunk(s) failed: {failed}. Rerun this command; finished "
            "chunks are skipped."
        )

    # Merge in page order. Chunks are contiguous and sorted by first page, so
    # concatenation preserves the book.
    pieces = sorted(out.glob("chunk-*/*.ocr.pdf"), key=lambda p: p.parent.name)
    texts = sorted(out.glob("chunk-*/*.ocr.txt"), key=lambda p: p.parent.name)
    merged_pdf = out / f"{args.pdf.stem}.ocr.pdf"
    merged_txt = out / f"{args.pdf.stem}.ocr.txt"
    subprocess.run(["pdfunite", *[str(p) for p in pieces], str(merged_pdf)], check=True)
    merged_txt.write_text(
        "\f".join(path.read_text(encoding="utf-8").rstrip("\n") for path in texts) + "\n",
        encoding="utf-8",
    )

    elapsed = time.time() - started
    report = {
        "pdf": str(args.pdf), "pages": [args.first_page, last], "dpi": args.dpi,
        "workers": len(ranges), "seconds": round(elapsed),
        "seconds_per_page": round(elapsed / (last - args.first_page + 1), 2),
        "outputs": {"pdf": str(merged_pdf), "text": str(merged_txt)},
        "chunks": [str(p.parent.name) for p in pieces],
    }
    (out / "book-ocr-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n{last - args.first_page + 1} pages in {elapsed/3600:.2f} h "
          f"({elapsed/(last - args.first_page + 1):.1f} s/page)")
    print(f"  {merged_pdf}\n  {merged_txt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
