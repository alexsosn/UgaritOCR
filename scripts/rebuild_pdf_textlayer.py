#!/usr/bin/env python3
"""Put a recognised text layer onto the original pages, keeping their images.

Re-rendering a scan to carry a text layer is what makes the output ten times the
original: a page scanned as one bit per pixel and stored as JBIG2 costs about
22 KB, while the same page re-rendered to RGB and deflated costs 336 KB. The
pixels are identical; only the encoding is wasteful.

So instead of rendering anything, this takes the two halves from where they
already are. The positions and the text come out of the OCR PDF, which is where
recognition left them; the images come from the original file untouched. The
original's own text layer is stripped first -- left in place it would sit
underneath the new one and every search would match both, the wrong one included.

Nothing is recognised here, which is the point: rebuilding costs minutes, not the
hours the OCR run itself took.

    uv run python scripts/rebuild_pdf_textlayer.py ORIGINAL.pdf OCR.pdf OUT.pdf
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
from pathlib import Path

logging.getLogger("pdfminer").setLevel(logging.ERROR)

import pikepdf  # noqa: E402
from pdfminer.high_level import extract_pages  # noqa: E402
from pdfminer.layout import LAParams, LTChar, LTTextContainer  # noqa: E402
from reportlab.pdfbase import pdfmetrics  # noqa: E402
from reportlab.pdfbase.ttfonts import TTFont  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402

PDF_UNITS_PER_INCH = 72
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ocr_pdf_textlayer import choose_font  # noqa: E402

#: Operators that paint glyphs. Everything else in a text object -- font
#: selection, positioning, the BT/ET pair -- can stay: with nothing drawn it has
#: no effect, and leaving it avoids rewriting more of the stream than necessary.
TEXT_SHOWING = {b"Tj", b"TJ", b"'", b'"'}

#: Glyph height as a fraction of the line pitch. A font's box is taller than
#: its nominal size, so this sits well below 1 to keep boxes off each other.
MAX_HEIGHT_OF_PITCH = 0.72


def lines_from_layout(layout_path: Path):
    """Read the geometry the recogniser wrote out, converted to PDF points.

    Preferred over reading the OCR PDF back, because the sidecar keeps each
    word's measured span -- taken from the recogniser's own character cuts --
    and a PDF preserves only whole lines. Uniformly stretching a line between
    its ends put words out by up to 22 pt on register lines with a wide gap
    before the page number, which is what made a selection miss first letters.
    """
    data = json.loads(layout_path.read_text(encoding="utf-8"))
    scale = PDF_UNITS_PER_INCH / data["dpi"]
    for page in data["pages"]:
        height = page["height"]
        lines = []
        for line in page["lines"]:
            lines.append({
                "text": line["text"],
                "bbox": (line["x0"] * scale, (height - line["y1"]) * scale,
                         line["x1"] * scale, (height - line["y0"]) * scale),
                "baseline": (height - line["baseline"]) * scale,
                "size": (line["y1"] - line["y0"]) * scale * 0.8,
                "words": [{"text": w["text"], "x0": w["x0"] * scale,
                           "x1": w["x1"] * scale} for w in (line.get("words") or [])],
            })
        yield lines, (page["width"] * scale, page["height"] * scale), \
            int(page.get("rotation", 0))


def recognised_lines(ocr_pdf: Path):
    """Yield, per page, the recognised lines with their boxes and page size."""
    for layout in extract_pages(str(ocr_pdf), laparams=LAParams()):
        lines = []
        for element in layout:
            if not isinstance(element, LTTextContainer):
                continue
            for line in element:
                chars = [c for c in getattr(line, "_objs", []) if isinstance(c, LTChar)]
                text = line.get_text().strip()
                if not text or not chars:
                    continue
                lines.append({"text": text, "bbox": line.bbox,
                              "size": max(c.size for c in chars)})
        yield lines, (layout.width, layout.height)


def strip_text(pdf: pikepdf.Pdf, page: pikepdf.Page) -> int:
    """Remove painted text from a page, leaving its images alone."""
    try:
        instructions = pikepdf.parse_content_stream(page)
    except pikepdf.PdfError:
        return 0
    kept, dropped = [], 0
    for instruction in instructions:
        if bytes(instruction.operator) in TEXT_SHOWING:
            dropped += 1
            continue
        kept.append(instruction)
    if dropped:
        page.Contents = pdf.make_stream(pikepdf.unparse_content_stream(kept))
    return dropped


def line_pitch(lines) -> dict[int, float]:
    """Vertical distance from each line to its nearest neighbour in the same column.

    Whole-page spacing will not do: on a two-column register the left and right
    columns interleave by height, so their centres alternate and the apparent
    pitch comes out at half the real one. Only lines that actually share
    horizontal space are neighbours.
    """
    centres = [((b[1] + b[3]) / 2, b[0], b[2]) for b in (line["bbox"] for line in lines)]
    pitch = {}
    for i, (yi, x0i, x1i) in enumerate(centres):
        best = None
        for j, (yj, x0j, x1j) in enumerate(centres):
            if i == j:
                continue
            overlap = min(x1i, x1j) - max(x0i, x0j)
            if overlap <= 0.2 * min(x1i - x0i, x1j - x0j):
                continue
            distance = abs(yi - yj)
            if distance > 0.5 and (best is None or distance < best):
                best = distance
        pitch[i] = best
    # A line with no neighbour in its column -- a running head, a lone entry --
    # would otherwise keep the recogniser's oversized height and go on
    # overlapping. Give it the page's typical spacing instead.
    known = sorted(v for v in pitch.values() if v)
    if known:
        typical = known[len(known) // 2]
        pitch = {i: (v if v else typical) for i, v in pitch.items()}
    return pitch


def overlay_for(lines, source_size, target_size, font_name: str,
                rotation: int = 0) -> bytes:
    """A one-page PDF holding only the invisible text, in the target's units.

    When the page was turned for recognition the coordinates describe the turned
    page, so the text is drawn in that frame and the frame is turned back. Doing
    it this way means the placement code below needs no notion of rotation at
    all: it lays out a landscape page as it always would, and the transform puts
    that page back onto the portrait sheet with the text running the way the
    print does. Selecting a word then follows the printed line rather than
    cutting across the column.
    """
    page_width, page_height = target_size
    source_width, source_height = source_size
    if rotation:
        # The turned page is as wide as the sheet is tall, and the other way
        # about; everything after this works in those units.
        width, height = page_height, page_width
    else:
        width, height = page_width, page_height
    x_scale = width / source_width
    y_scale = height / source_height

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=(page_width, page_height))
    if rotation:
        # A clockwise turn of the page is an anticlockwise turn of the frame.
        pdf.saveState()
        pdf.translate(page_width if rotation == -90 else 0,
                      0 if rotation == -90 else page_height)
        pdf.rotate(90 if rotation == -90 else -90)
    pitch = line_pitch(lines)
    for index, line in enumerate(lines):
        x0, y0, x1, y1 = line["bbox"]
        target_width = (x1 - x0) * x_scale
        if target_width <= 0:
            continue
        size = max(1.0, line["size"] * y_scale)
        # The recogniser's polygon is deliberately extruded downward so that
        # subscript diacritics survive the crop. Taking the glyph height from it
        # makes the invisible text taller than the line pitch, and boxes that
        # overlap their neighbours turn a drag across one word into a vertical
        # band through the whole column. Cap the size at the real spacing.
        neighbour = pitch.get(index)
        if neighbour:
            size = min(size, MAX_HEIGHT_OF_PITCH * neighbour * y_scale)
        # One stretched run per line puts the glyphs in the wrong places: the
        # print spaces words unevenly -- a wide gap before each page number --
        # while a single horizontal scale spreads that slack uniformly. The
        # error accumulates along the line, and a selection that follows the ink
        # then misses the first letters of a word. Placing each word at its own
        # share of the width keeps the error inside one word instead.
        measured = line.get("words")
        if measured:
            # Real spans from the recogniser: place each word where it was read,
            # not where arithmetic puts it.
            baseline = line.get("baseline", y0) * y_scale
            for word in measured:
                drawn = pdfmetrics.stringWidth(word["text"], font_name, size)
                if drawn <= 0:
                    continue
                run = pdf.beginText(word["x0"] * x_scale, baseline)
                run.setTextRenderMode(3)
                run.setFont(font_name, size)
                run.setHorizScale(100.0 * (word["x1"] - word["x0"]) * x_scale / drawn)
                run.textOut(word["text"])
                pdf.drawText(run)
            continue

        words = line["text"].split()
        if not words:
            continue
        natural = pdfmetrics.stringWidth(line["text"], font_name, size)
        if natural <= 0:
            continue
        stretch = target_width / natural
        cursor = x0 * x_scale
        space = pdfmetrics.stringWidth(" ", font_name, size) * stretch
        for word in words:
            width = pdfmetrics.stringWidth(word, font_name, size)
            text_object = pdf.beginText(cursor, y0 * y_scale)
            text_object.setTextRenderMode(3)
            text_object.setFont(font_name, size)
            if width > 0:
                text_object.setHorizScale(100.0 * stretch)
            text_object.textOut(word)
            pdf.drawText(text_object)
            cursor += width * stretch + space
    # Before showPage, which resets the state stack: restoring after it pops
    # from an empty stack.
    if rotation:
        pdf.restoreState()
    pdf.showPage()
    pdf.save()
    return buffer.getvalue()


def apply_layout(original_pdf: Path, pages, output: Path, font_name: str,
                 first_page: int = 1, last_page: int | None = None) -> dict:
    """Strip the old text from each page and lay the recognised text over it.

    The images are never touched, which is the whole point: a scanned page is
    already stored as one bit per pixel under JBIG2 at about 22 KB, while the
    same page re-rendered to RGB and deflated costs 336 KB. Rebuilding the
    raster to carry a text layer is what made the output ten times the original.
    """
    pdf = pikepdf.open(original_pdf)
    last = last_page or len(pdf.pages)
    stripped = placed = 0
    for index, (lines, source_size, rotation) in enumerate(pages):
        page_number = first_page + index
        if page_number > last:
            break
        page = pdf.pages[page_number - 1]
        # Poppler applies /Rotate before it writes the image Kraken sees. Keep
        # the PDF in that same displayed coordinate system: flattening moves
        # the rotation into the existing content and swaps the page boxes where
        # necessary, without touching the raster XObject. Drawing landscape
        # OCR coordinates into a portrait MediaBox produces tall, scattered
        # selection boxes on /Rotate 90 table pages.
        if int(page.obj.get("/Rotate", 0)) % 360:
            page.flatten_rotation()
        stripped += strip_text(pdf, page)
        # pdftoppm rasterises the MediaBox, so the recognised coordinates are
        # MediaBox coordinates; targeting the CropBox would scale and shift them.
        box = [float(v) for v in page.mediabox]
        target = (box[2] - box[0], box[3] - box[1])
        overlay = pikepdf.open(io.BytesIO(overlay_for(lines, source_size, target, font_name, rotation)))
        page.add_overlay(overlay.pages[0], rect=pikepdf.Rectangle(*box))
        placed += len(lines)
        if page_number % 100 == 0:
            print(f"  page {page_number}: {placed} lines placed", flush=True)
    # Keep only the pages this call covered. Overlaying onto the original means
    # the document open here is the whole book: saving it whole would make every
    # worker in a parallel run emit all 502 pages, and merging four such chunks
    # gives four copies of the book rather than one.
    #
    # Copying the wanted pages into a fresh document is what actually drops the
    # rest. Deleting pages only unlinks them -- their images stay in the file,
    # and a three-page chunk still weighed the full 22 MB.
    if first_page > 1 or last < len(pdf.pages):
        chunk = pikepdf.Pdf.new()
        for number in range(first_page - 1, last):
            chunk.pages.append(pdf.pages[number])
        chunk.save(output)
        pages_written = len(chunk.pages)
        chunk.close()
    else:
        pdf.save(output)
        pages_written = len(pdf.pages)
    return {"lines": placed, "pages": pages_written,
            "text_operators_removed": stripped,
            "megabytes": round(output.stat().st_size / 1024**2, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("original", type=Path, help="The scanned PDF, with its images")
    parser.add_argument("ocr_pdf", type=Path, help="The re-OCRed PDF, with the text layer")
    parser.add_argument("output", type=Path)
    parser.add_argument("--font", type=Path, default=None)
    parser.add_argument("--layout", type=Path, default=None,
                        help="Geometry written by ocr_pdf_textlayer.py.")
    parser.add_argument("--first-page", type=int, default=1)
    parser.add_argument("--last-page", type=int)
    args = parser.parse_args()

    for path in (args.original, args.ocr_pdf):
        if not path.is_file():
            raise FileNotFoundError(path)

    font_path = choose_font(args.font)
    font_name = "UgariticTextLayer"
    pdfmetrics.registerFont(TTFont(font_name, str(font_path)))

    layout = args.layout or args.ocr_pdf.with_name(
        args.ocr_pdf.name.replace(".ocr.pdf", ".ocr-layout.json"))
    if layout.is_file():
        print(f"using measured geometry from {layout.name}", flush=True)
        pages = lines_from_layout(layout)
    else:
        print("no layout sidecar; falling back to line boxes read from the PDF", flush=True)
        pages = recognised_lines(args.ocr_pdf)

    result = apply_layout(args.original, pages, args.output, font_name,
                          args.first_page, args.last_page)
    placed, stripped = result["lines"], result["text_operators_removed"]
    last = args.last_page or placed and result["lines"] or 0
    print(f"\n{placed} lines -> {args.output} ({result['megabytes']} MB)")
    print(f"  text-showing operators removed from the original: {stripped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
