#!/usr/bin/env python3
"""OCR a page range from a two-column scholarly PDF with padded baselines."""

from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from PIL import Image, ImageDraw
from shapely import affinity
from shapely.geometry import Polygon, box

from kraken import binarization, blla, rpred
from kraken.containers import Segmentation
from kraken.lib.models import load_any
from kraken.lib.vgsl import TorchVGSLModel


@dataclass
class TextFragment:
    text: str
    x_min: int
    x_max: int
    y: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path, help="Input PDF")
    parser.add_argument("model", type=Path, help="Kraken recognition model")
    parser.add_argument("output_dir", type=Path, help="Output directory")
    parser.add_argument("--first-page", type=int, required=True)
    parser.add_argument("--last-page", type=int, required=True)
    parser.add_argument("--dpi", type=int, default=350)
    parser.add_argument(
        "--bottom-padding",
        type=int,
        default=12,
        help="Pixels added below each line polygon at the selected DPI",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device used by Kraken (for example cpu, mps, cuda:0)",
    )
    parser.add_argument(
        "--keep-rendered",
        action="store_true",
        help="Keep rendered and binarized page images in the output directory",
    )
    parser.add_argument(
        "--reuse-rendered",
        action="store_true",
        help="Reuse an existing rendered/ directory instead of invoking pdftoppm",
    )
    return parser.parse_args()


def render_pages(
    pdf: Path,
    render_dir: Path,
    first_page: int,
    last_page: int,
    dpi: int,
) -> None:
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("pdftoppm is required but was not found on PATH")
    render_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "pdftoppm",
            "-f",
            str(first_page),
            "-l",
            str(last_page),
            "-r",
            str(dpi),
            "-gray",
            "-png",
            str(pdf),
            str(render_dir / "page"),
        ],
        check=True,
    )


def find_rendered_page(render_dir: Path, page_number: int) -> Path:
    """Locate the render of one page, whatever width pdftoppm padded it to.

    pdftoppm zero-pads the suffix to the digit count of the *document's* last
    page, not of the page it is writing, so page 65 of a 905-page book lands in
    ``page-065.png``. Matching fixed widths therefore fails whenever the
    requested page has fewer digits than the document length; the number is
    parsed instead.
    """
    candidates = [
        path
        for path in sorted(render_dir.glob("page-*.png"))
        if path.stem[len("page-") :].lstrip("0").rjust(1, "0") == str(page_number)
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one rendered image for PDF page {page_number}, found {candidates}"
        )
    return candidates[0]


def extend_line_bottom(
    segmentation: Segmentation,
    amount: int,
    image_size: tuple[int, int],
) -> Segmentation:
    """Extrude baseline polygons downward while keeping them inside the image."""
    if amount <= 0:
        return segmentation

    image_bounds = box(0, 0, image_size[0] - 1, image_size[1] - 1)
    padded_lines = []
    for line in segmentation.lines:
        polygon = Polygon(line.boundary)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        padded = polygon.union(affinity.translate(polygon, yoff=amount)).intersection(image_bounds)
        if padded.geom_type == "MultiPolygon":
            padded = max(padded.geoms, key=lambda geom: geom.area)
        boundary = [(round(x), round(y)) for x, y in padded.exterior.coords]
        padded_lines.append(dataclasses.replace(line, boundary=boundary))
    return dataclasses.replace(segmentation, lines=padded_lines)


def _group_rows(fragments: list[TextFragment], tolerance: int = 10) -> list[list[TextFragment]]:
    rows: list[list[TextFragment]] = []
    for fragment in sorted(fragments, key=lambda item: (item.y, item.x_min)):
        if rows and abs(fragment.y - mean(item.y for item in rows[-1])) <= tolerance:
            rows[-1].append(fragment)
        else:
            rows.append([fragment])
    return rows


def _row_text(row: list[TextFragment]) -> str:
    return " ".join(fragment.text.strip() for fragment in sorted(row, key=lambda item: item.x_min) if fragment.text.strip())


def reconstruct_page_lines(predictions: list[Any], image_size: tuple[int, int]) -> list[str]:
    """Merge same-row fragments and impose header/left-column/right-column order."""
    width, height = image_size
    fragments = []
    for prediction in predictions:
        text = unicodedata.normalize("NFC", prediction.prediction).strip()
        if not text:
            continue
        xs = [point[0] for point in prediction.boundary]
        ys = [point[1] for point in prediction.baseline]
        fragments.append(TextFragment(text, min(xs), max(xs), mean(ys)))

    header_limit = height * 0.08
    header = [fragment for fragment in fragments if fragment.y < header_limit]
    body = [fragment for fragment in fragments if fragment.y >= header_limit]
    lines = [_row_text(row) for row in _group_rows(header)]

    spanning = [fragment for fragment in body if fragment.x_max - fragment.x_min >= width * 0.45]
    body = [fragment for fragment in body if fragment not in spanning]
    midpoint = width / 2
    left = [fragment for fragment in body if (fragment.x_min + fragment.x_max) / 2 < midpoint]
    right = [fragment for fragment in body if (fragment.x_min + fragment.x_max) / 2 >= midpoint]

    left_rows = _group_rows(left)
    right_rows = _group_rows(right)
    spanning_rows = _group_rows(spanning)
    for span_row in spanning_rows:
        span_y = mean(fragment.y for fragment in span_row)
        before_left = [row for row in left_rows if mean(fragment.y for fragment in row) < span_y - 10]
        before_right = [row for row in right_rows if mean(fragment.y for fragment in row) < span_y - 10]
        lines.extend(_row_text(row) for row in before_left)
        lines.extend(_row_text(row) for row in before_right)
        left_rows = [row for row in left_rows if row not in before_left]
        right_rows = [row for row in right_rows if row not in before_right]

        same_left = [row for row in left_rows if abs(mean(fragment.y for fragment in row) - span_y) <= 10]
        same_right = [row for row in right_rows if abs(mean(fragment.y for fragment in row) - span_y) <= 10]
        merged = span_row + [fragment for row in same_left + same_right for fragment in row]
        lines.append(_row_text(merged))
        left_rows = [row for row in left_rows if row not in same_left]
        right_rows = [row for row in right_rows if row not in same_right]

    lines.extend(_row_text(row) for row in left_rows)
    lines.extend(_row_text(row) for row in right_rows)
    return [line for line in lines if line]


def draw_padding_overlay(
    image: Image.Image,
    original: Segmentation,
    padded: Segmentation,
    output_path: Path,
) -> None:
    overlay = image.convert("RGB")
    draw = ImageDraw.Draw(overlay)
    for old_line, new_line in zip(original.lines, padded.lines, strict=True):
        draw.line(old_line.boundary, fill=(220, 30, 30), width=2)
        draw.line(new_line.boundary, fill=(20, 110, 235), width=2)
        draw.line(old_line.baseline, fill=(25, 170, 70), width=2)
    overlay.save(output_path)


#: How many of a page's lines must stand taller than they run wide before the
#: other orientations are tried at all. This only opens the question -- the
#: answer comes from measuring each orientation -- so it is set low enough to
#: catch a page whose sideways text the segmenter has half missed. An ordinary
#: page of prose scores zero here and costs nothing.
SIDEWAYS_SHARE = 0.25


def vertical_share(segmentation) -> float:
    """Fraction of detected lines that stand taller than they run wide."""
    if not segmentation.lines:
        return 0.0
    return 1.0 - horizontal_lines(segmentation) / len(segmentation.lines)


def horizontal_lines(segmentation) -> int:
    """How many detected lines run wider than they stand tall."""
    count = 0
    for line in segmentation.lines:
        xs = [point[0] for point in line.boundary]
        ys = [point[1] for point in line.boundary]
        if (max(xs) - min(xs)) > (max(ys) - min(ys)):
            count += 1
    return count


def upright_page(image, segmenter, device: str):
    """The page the right way up, its segmentation, and the turn applied.

    Comparative tables are often printed at ninety degrees on an otherwise
    portrait sheet. Nothing in the file admits it -- the page is portrait and
    /Rotate is 0 -- so only the segmentation gives it away, and read as printed
    the recogniser takes the table's columns for lines and returns noise. On a
    measured page this was the difference between one stray character and six
    recovered lines.

    The orientation is chosen by counting the lines that run wider than they
    stand tall, which is what an ordinary text line does, and keeping whichever
    orientation yields most. Counting the vertical ones instead is not enough:
    on a sideways page the segmenter does not merely turn the lines, it breaks
    them, so a ratio taken over the wreckage is unstable where a count of good
    lines is not.

    What this cannot settle is which way up a turned page belongs, since both
    turns leave the lines equally horizontal and one of them leaves the text
    upside down. Two candidate signals were measured and neither separates
    them: the recogniser's mean confidence preferred the upside-down reading
    (0.907 against 0.897), and the baseline's seat within the line box barely
    moved, because the segmenter places baselines assuming upright text and so
    puts them low whichever way the page is turned. Ties therefore go to a
    clockwise turn -- the convention for a sideways table in a Western book,
    where the text runs bottom to top -- and on real pages the line count
    usually settles it before the tie is reached.
    """
    segmentation = blla.segment(image, model=segmenter, device=device)
    if vertical_share(segmentation) < SIDEWAYS_SHARE:
        return image, segmentation, 0

    # Order matters: a tie keeps the earliest, so the page stays as printed
    # unless turning it genuinely helps, and a turn defaults to clockwise.
    candidates = [(0, image, segmentation)]
    for turn in (-90, 90):
        turned = image.rotate(turn, expand=True)
        candidates.append(
            (turn, turned, blla.segment(turned, model=segmenter, device=device))
        )
    turn, chosen, chosen_segmentation = max(
        candidates, key=lambda candidate: horizontal_lines(candidate[2])
    )
    return chosen, chosen_segmentation, turn


def recognize_page(
    image_path: Path,
    segmenter: TorchVGSLModel,
    recognizer,
    device: str,
    bottom_padding: int,
    qa_overlay_path: Path | None = None,
) -> tuple[list[str], int]:
    with Image.open(image_path) as source:
        image = binarization.nlbin(source.convert("L"))
    image, segmentation, _turn = upright_page(image, segmenter, device)
    padded = extend_line_bottom(segmentation, bottom_padding, image.size)
    if qa_overlay_path is not None:
        draw_padding_overlay(image, segmentation, padded, qa_overlay_path)
    predictions = list(rpred.rpred(recognizer, image, padded, bidi_reordering=True))
    return reconstruct_page_lines(predictions, image.size), len(segmentation.lines)


def main() -> int:
    args = parse_args()
    if args.first_page > args.last_page:
        raise ValueError("--first-page must be no greater than --last-page")
    if not args.pdf.is_file():
        raise FileNotFoundError(args.pdf)
    if not args.model.is_file():
        raise FileNotFoundError(args.model)

    output_dir = args.output_dir.resolve()
    pages_dir = output_dir / "pages"
    render_dir = output_dir / "rendered"
    qa_dir = output_dir / "qa"
    pages_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    if not args.reuse_rendered:
        render_pages(args.pdf, render_dir, args.first_page, args.last_page, args.dpi)

    print(f"Loading recognition model: {args.model}", flush=True)
    recognizer = load_any(args.model, device=args.device)
    segmenter_path = Path(blla.__file__).with_name("blla.mlmodel")
    segmenter = TorchVGSLModel.load_model(segmenter_path)

    page_texts: list[str] = []
    metrics: list[dict[str, int]] = []
    qa_pages = {args.first_page, (args.first_page + args.last_page) // 2, args.last_page}
    total = args.last_page - args.first_page + 1
    for index, page_number in enumerate(range(args.first_page, args.last_page + 1), start=1):
        print(f"[{index}/{total}] OCR PDF page {page_number}", flush=True)
        image_path = find_rendered_page(render_dir, page_number)
        qa_path = qa_dir / f"page-{page_number:04d}-padding.png" if page_number in qa_pages else None
        lines, line_count = recognize_page(
            image_path,
            segmenter,
            recognizer,
            args.device,
            args.bottom_padding,
            qa_path,
        )
        text = "\n".join(lines).strip()
        (pages_dir / f"page-{page_number:04d}.txt").write_text(text + "\n", encoding="utf-8")
        page_texts.append(text)
        metrics.append(
            {
                "pdf_page": page_number,
                "segment_count": line_count,
                "output_line_count": len(lines),
                "character_count": len(text),
            }
        )
        print(
            f"[{index}/{total}] page {page_number}: {line_count} segments, "
            f"{len(lines)} lines, {len(text)} characters",
            flush=True,
        )

    document_path = output_dir / f"pages-{args.first_page:04d}-{args.last_page:04d}.txt"
    document_path.write_text("\n\f\n".join(page_texts) + "\n", encoding="utf-8")
    manifest = {
        "first_pdf_page": args.first_page,
        "last_pdf_page": args.last_page,
        "dpi": args.dpi,
        "bottom_padding_pixels": args.bottom_padding,
        "model": args.model.name,
        "pages": metrics,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if not args.keep_rendered:
        shutil.rmtree(render_dir)
    print(f"Wrote combined OCR to {document_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
