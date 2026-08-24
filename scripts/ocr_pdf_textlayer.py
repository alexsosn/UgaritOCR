#!/usr/bin/env python3
"""Re-OCR a PDF and give it a new text layer in Ugaritological transliteration.

Two files come out: a PDF whose pages carry an invisible text layer produced by
this model, and the same text as plain UTF-8, plus a sidecar recording where
every word was read. This is for reading and searching a scanned book.

The original pages are kept exactly as they are -- nothing is re-rendered, so a
scan stays the size it was. Only the text changes hands: whatever text layer the
file already had is removed first, since left in place it would sit underneath
the new one and every search would match both.

Recognition is imported from ``ocr_pdf_range.py`` rather than reimplemented, so
this cannot drift away from the CLI and the MCP server.

    uv run python scripts/ocr_pdf_textlayer.py <pdf> <model> <output-dir> \
        --first-page 1 --last-page 4
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
_PIPELINE = PROJECT_ROOT / "scripts" / "ocr_pdf_range.py"

#: Points per inch in PDF user space.
PDF_UNITS_PER_INCH = 72


def initialise_device(device: str) -> None:
    """Touch CUDA before importing the OCR and PDF native-library stacks.

    On Kaggle's P100, the first CUDA initialisation segfaults after
    ``render_pages`` has loaded the segmentation stack and invoked pdftoppm,
    although rendering, each OCR stage, and CUDA all work in clean processes.
    Initialising the requested CUDA device here keeps driver setup ahead of
    that combination. CPU and other devices retain their existing lazy
    behaviour.
    """
    if not device.startswith("cuda"):
        return
    import torch

    print(f"Initialising CUDA before OCR imports: {device}", flush=True)
    torch.empty(1, device=device)


#: Wide-coverage fonts, in preference order. The layer is invisible, but the
#: text still has to be *encoded*, and a font without ḥ, ṯ or ʿ silently maps
#: them to notdef -- the page would then extract as gibberish while looking
#: perfect. Override with --font.
FONT_CANDIDATES = (
    "/Library/Fonts/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
)


def page_count(pdf: Path) -> int:
    """Total pages, so --last-page can be omitted for a short document."""
    if shutil.which("pdfinfo") is None:
        raise RuntimeError("--last-page is required when pdfinfo is not on PATH")
    output = subprocess.run(
        ["pdfinfo", str(pdf)], check=True, capture_output=True, text=True
    ).stdout
    for line in output.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":", 1)[1])
    raise RuntimeError(f"pdfinfo reported no page count for {pdf}")


def load_pipeline():
    """Import the recognition pipeline as a module, so the logic stays shared."""
    if not _PIPELINE.is_file():
        raise FileNotFoundError(f"Expected the OCR pipeline at {_PIPELINE}")
    spec = importlib.util.spec_from_file_location("_ugaritic_pipeline", _PIPELINE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


#: Directories a system keeps fonts in. Searched when none of the named
#: candidates is present, which is the normal state of a container: the paths
#: above name the files a desktop install puts there, and a stripped image has
#: neither those files nor nothing at all -- it has different ones.
FONT_DIRECTORIES = (
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    "/Library/Fonts",
    "/System/Library/Fonts",
    str(Path.home() / ".fonts"),
    str(Path.home() / "Library/Fonts"),
)

#: What the text layer has to be able to encode: the transliteration letters
#: and editorial brackets that a Ugaritological page is made of. A font missing
#: these produces a searchable PDF whose search fails on the words that matter.
FONT_PROBE = "ḥṣṭṯẓšśḏḍġāēīōūʾʿảỉủ⸢⸣⟨⟩"


def font_covers_probe(path: Path) -> bool:
    """Whether a font can encode the characters this text layer needs."""
    try:
        return not uncovered_characters(path, FONT_PROBE)
    except Exception:
        return False


def choose_font(explicit: Path | None) -> Path:
    """A font wide enough for the transliteration, wherever this is running.

    A fixed list of paths is not enough. It was written from desktop installs
    and a container has its own idea of where fonts live and which are present:
    on a Kaggle image not one of the named candidates existed, and recognition
    of a 500-page book died on the first chunk after the model had already been
    downloaded and verified.
    """
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(explicit)
        return explicit
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            return path
    # Nothing where it was expected: look at what is actually installed, and
    # take the first font that can encode the characters this text needs.
    for directory in FONT_DIRECTORIES:
        root = Path(directory)
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.ttf")):
            if font_covers_probe(path):
                return path
    raise RuntimeError(
        "No font found that covers Ugaritological transliteration. Pass --font "
        "with a TrueType font covering Latin Extended Additional, or install "
        "one (on Debian and Ubuntu, `apt-get install fonts-dejavu-core`). "
        f"Looked at: {', '.join(FONT_CANDIDATES)} and every .ttf under "
        f"{', '.join(FONT_DIRECTORIES)}"
    )


def uncovered_characters(font_path: Path, text: str) -> set[str]:
    """Characters the font cannot encode, which would extract as notdef."""
    try:
        from fontTools.ttLib import TTFont as FontToolsFont
    except ImportError:  # pragma: no cover - fontTools ships with kraken
        return set()
    with FontToolsFont(str(font_path), fontNumber=0, lazy=True) as font:
        covered = set()
        for table in font["cmap"].tables:
            covered.update(table.cmap)
    return {ch for ch in set(text) if ch.isprintable() and ord(ch) not in covered}


def word_boxes(raw: str, prediction, line_right: float):
    """Where each word actually sits, from the recogniser's own character cuts.

    ``cuts`` gives a vertical line per character, so a word runs from the cut of
    its first character to the cut after its last. Without this the layer can
    only stretch a line uniformly between its two ends, which puts glyphs
    wherever the arithmetic lands: on a register line with a wide gap before the
    page number that was out by up to 22 pt, enough that selecting a word missed
    its first letters.
    """
    cuts = getattr(prediction, "cuts", None)
    if not cuts or len(cuts) != len(raw):
        return []
    starts = [min(point[0] for point in cut) for cut in cuts]
    words, start = [], None
    for index, character in enumerate(raw):
        if character.isspace():
            if start is not None:
                words.append((raw[start:index], starts[start], starts[index]))
                start = None
        elif start is None:
            start = index
    if start is not None:
        words.append((raw[start:], starts[start], line_right))
    return [
        {"text": unicodedata.normalize("NFC", word), "x0": float(x0), "x1": float(x1)}
        for word, x0, x1 in words
        if word.strip() and x1 > x0
    ]


def recognise_page(pipeline, image_path: Path, segmenter, recogniser, device, bottom_padding):
    """Recognised lines with their boxes, plus the page's reading-order text.

    ``ocr_pdf_range.recognize_page`` returns reading order only; the text layer
    also needs where each line sits, so the same steps are run here and both
    results are taken from one recognition pass.
    """
    from PIL import Image

    with Image.open(image_path) as source:
        page = source.convert("L")
        binarised = pipeline.binarization.nlbin(page)
    binarised, segmentation, turn = pipeline.upright_page(binarised, segmenter, device)
    padded = pipeline.extend_line_bottom(segmentation, bottom_padding, binarised.size)
    predictions = list(pipeline.rpred.rpred(recogniser, binarised, padded, bidi_reordering=True))

    placed = []
    for prediction in predictions:
        raw = prediction.prediction
        text = unicodedata.normalize("NFC", raw).strip()
        if not text:
            continue
        xs = [point[0] for point in prediction.boundary]
        ys = [point[1] for point in prediction.boundary]
        baseline = [point[1] for point in prediction.baseline] or ys
        placed.append(
            {
                "text": text,
                "x0": min(xs), "x1": max(xs),
                "y0": min(ys), "y1": max(ys),
                "baseline": mean(baseline),
                "words": word_boxes(raw, prediction, max(xs)),
            }
        )
    reading_order = pipeline.reconstruct_page_lines(predictions, binarised.size)
    # The size reported is the turned page's, because that is the frame the
    # coordinates above are in. The turn travels with them so the overlay can
    # put the text back where the printed line actually runs.
    return placed, reading_order, binarised.size, turn


#: Glyph height as a fraction of the line pitch. A font's box is taller than its
#: nominal size, so this stays well under 1: boxes that reach into the line above
#: and below turn a drag across one word into a vertical band down the column.
MAX_HEIGHT_OF_PITCH = 0.72


def line_pitch(lines):
    """Distance from each line to its nearest neighbour in the same column.

    Page-wide spacing will not do: on a two-column register the columns
    interleave by height, so their baselines alternate and the apparent pitch
    comes out at half the real one. Only lines sharing horizontal space count.
    """
    pitch = {}
    for i, line in enumerate(lines):
        best = None
        for j, other in enumerate(lines):
            if i == j:
                continue
            overlap = min(line["x1"], other["x1"]) - max(line["x0"], other["x0"])
            if overlap <= 0.2 * min(line["x1"] - line["x0"], other["x1"] - other["x0"]):
                continue
            distance = abs(line["baseline"] - other["baseline"])
            if distance > 1 and (best is None or distance < best):
                best = distance
        pitch[i] = best
    known = sorted(v for v in pitch.values() if v)
    if known:
        typical = known[len(known) // 2]
        pitch = {i: (v or typical) for i, v in pitch.items()}
    return pitch


def draw_page(pdf: canvas.Canvas, image_path: Path, lines, dpi: int, font_name: str) -> None:
    """One page: the rendered image, then the same text over it, invisible."""
    from PIL import Image
    from reportlab.lib.utils import ImageReader
    from reportlab.pdfbase import pdfmetrics

    with Image.open(image_path) as image:
        width_pt = image.width * PDF_UNITS_PER_INCH / dpi
        height_pt = image.height * PDF_UNITS_PER_INCH / dpi
        pdf.setPageSize((width_pt, height_pt))
        pdf.drawImage(ImageReader(image), 0, 0, width=width_pt, height=height_pt)

    scale = PDF_UNITS_PER_INCH / dpi
    pitch = line_pitch(lines)
    for index, line in enumerate(lines):
        target_width = (line["x1"] - line["x0"]) * scale
        if target_width <= 0:
            continue
        # The segmentation polygon is extruded downward so under-diacritics
        # survive the crop; taking the glyph height from it makes the invisible
        # text taller than the line pitch. Cap it at the real spacing.
        size = max(1.0, (line["y1"] - line["y0"]) * scale * 0.8)
        neighbour = pitch.get(index)
        if neighbour:
            size = min(size, MAX_HEIGHT_OF_PITCH * neighbour * scale)
        baseline_y = height_pt - line["baseline"] * scale

        runs = line.get("words") or [
            {"text": line["text"], "x0": line["x0"], "x1": line["x1"]}
        ]
        for run in runs:
            drawn = pdfmetrics.stringWidth(run["text"], font_name, size)
            if drawn <= 0:
                continue
            text_object = pdf.beginText(run["x0"] * scale, baseline_y)
            text_object.setTextRenderMode(3)  # invisible: the image shows it
            text_object.setFont(font_name, size)
            # Each word is fitted to its own measured span, so an error in one
            # word cannot push the rest of the line out of place.
            text_object.setHorizScale(100.0 * (run["x1"] - run["x0"]) * scale / drawn)
            text_object.textOut(run["text"])
            pdf.drawText(text_object)
    pdf.showPage()


def run(
    pdf: Path,
    model: Path,
    output_dir: Path,
    first_page: int = 1,
    last_page: int | None = None,
    dpi: int = 300,
    device: str = "cpu",
    bottom_padding: int = 6,
    font: Path | None = None,
    keep_render: bool = False,
    on_page=None,
    should_cancel=None,
) -> dict:
    """Re-OCR ``pdf`` into a searchable PDF and a text file. Returns the report.

    Kept separate from ``main`` so the MCP server calls exactly the code the
    command line does, instead of shelling out or reimplementing it.
    """
    if not pdf.is_file():
        raise FileNotFoundError(pdf)
    if not model.is_file():
        raise FileNotFoundError(model)

    # This has to precede load_pipeline(), font discovery, and rendering. Those
    # operations load the segmentation stack and invoke pdftoppm, the measured
    # combination that triggers a first-initialisation crash on Kaggle's P100.
    initialise_device(device)

    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    pipeline = load_pipeline()
    font_path = choose_font(font)
    font_name = "UgariticTextLayer"
    pdfmetrics.registerFont(TTFont(font_name, str(font_path)))

    if last_page is None:
        last_page = page_count(pdf)
    if first_page > last_page:
        raise ValueError("first_page must be no greater than last_page")

    out = output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    render_dir = out / "render"
    stem = pdf.stem
    pdf_path = out / f"{stem}.ocr.pdf"
    txt_path = out / f"{stem}.ocr.txt"

    print(f"Rendering pages {first_page}-{last_page} at {dpi} dpi", flush=True)
    pipeline.render_pages(pdf, render_dir, first_page, last_page, dpi)

    print(f"Loading recognition model: {model}", flush=True)
    recogniser = pipeline.load_any(model, device=device)
    segmenter = pipeline.TorchVGSLModel.load_model(
        Path(pipeline.blla.__file__).with_name("blla.mlmodel")
    )

    pages_text: list[str] = []
    # Geometry is written out beside the text because it is the expensive part
    # and the PDF does not preserve it. With this file a page can be rebuilt --
    # different font, different image encoding, layered onto the original scan --
    # in seconds instead of re-running recognition for hours.
    layout: list[dict] = []
    total_lines = 0
    total = last_page - first_page + 1
    for index, page_number in enumerate(range(first_page, last_page + 1), start=1):
        if should_cancel is not None and should_cancel():
            raise RuntimeError("Cancelled")
        image_path = pipeline.find_rendered_page(render_dir, page_number)
        placed, reading_order, page_size, turn = recognise_page(
            pipeline, image_path, segmenter, recogniser, device, bottom_padding
        )
        pages_text.append("\n".join(reading_order))
        # page_size is the frame the coordinates are in, which is the turned
        # page when there was a turn -- reading it off the file on disk instead
        # would describe a page these coordinates do not belong to.
        layout.append({"page": page_number, "width": page_size[0],
                       "height": page_size[1], "rotation": turn,
                       "lines": placed})
        total_lines += len(placed)
        print(f"[page {page_number}] {len(placed)} lines", flush=True)
        if on_page is not None:
            on_page(index, total, {"pdf_page": page_number, "lines": len(placed)})
    # Form feed between pages, the separator pdftotext uses, so this output can
    # stand in for it.
    text = "\f".join(pages_text) + "\n"
    txt_path.write_text(text, encoding="utf-8")

    # The searchable PDF is the original file with the old text swapped for this
    # one -- never a re-render. Rebuilding the raster is what previously made the
    # output ten times the size of the book it came from, for identical pixels.
    # Imported here rather than at module scope: the rebuild script needs
    # this module's font chooser, so a top-level import would be circular.
    from rebuild_pdf_textlayer import apply_layout, lines_from_layout

    layout_path = out / f"{stem}.ocr-layout.json"
    layout_path.write_text(
        json.dumps({"dpi": dpi, "pages": layout}, ensure_ascii=False), encoding="utf-8")
    overlay = apply_layout(pdf, lines_from_layout(layout_path), pdf_path, font_name,
                           first_page, last_page)
    print(f"  {overlay['lines']} lines onto the original pages, "
          f"{overlay['text_operators_removed']} old text operators removed "
          f"({overlay['megabytes']} MB)", flush=True)

    missing = uncovered_characters(font_path, text)
    if not keep_render:
        shutil.rmtree(render_dir, ignore_errors=True)

    report = {
        "pdf": str(pdf),
        "pages": [first_page, last_page],
        "dpi": dpi,
        "model": str(model),
        "font": str(font_path),
        "lines": total_lines,
        "characters": len(text),
        "uncovered_characters": sorted(missing),
        "outputs": {"pdf": str(pdf_path), "text": str(txt_path)},
    }
    (out / f"{stem}.ocr.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report["outputs"]["layout"] = str(layout_path)
    report["megabytes"] = overlay["megabytes"]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("model", type=Path, help="Kraken recognition model")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--first-page", type=int, default=1)
    parser.add_argument("--last-page", type=int)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--bottom-padding", type=int, default=6)
    parser.add_argument("--font", type=Path, default=None,
                        help="TrueType font used to encode the invisible layer.")
    parser.add_argument("--keep-render", action="store_true",
                        help="Keep the intermediate page images.")
    args = parser.parse_args()

    report = run(
        pdf=args.pdf,
        model=args.model,
        output_dir=args.output_dir,
        first_page=args.first_page,
        last_page=args.last_page,
        dpi=args.dpi,
        device=args.device,
        bottom_padding=args.bottom_padding,
        font=args.font,
        keep_render=args.keep_render,
    )
    outputs = report["outputs"]
    print(f"\n{report['lines']} lines -> {outputs['pdf']}\n"
          f"{' ' * len(str(report['lines']))}          {outputs['text']}")
    if report["uncovered_characters"]:
        print(f"WARNING: {Path(report['font']).name} cannot encode "
              f"{''.join(report['uncovered_characters'])!r}; those characters will "
              "not extract correctly", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
