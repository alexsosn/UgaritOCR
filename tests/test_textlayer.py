"""Where the invisible text lands, and how much of the book a chunk carries.

Both are things a reader notices immediately and a return value does not
report: text that sits off the print cannot be selected, and a chunk that
carries every page turns a four-worker run into four copies of the book.
"""
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pikepdf
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import rebuild_pdf_textlayer as layer
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from ocr_pdf_textlayer import choose_font, run


class DeviceInitialisationTests(unittest.TestCase):
    def test_device_is_initialised_before_the_pipeline_import(self) -> None:
        """The Kaggle P100 crashes if rendering wins this race."""
        import tempfile

        order = []
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pdf = root / "book.pdf"
            model = root / "model.mlmodel"
            pdf.touch()
            model.touch()
            with (
                patch("ocr_pdf_textlayer.initialise_device",
                      side_effect=lambda device: order.append(("device", device))),
                patch("ocr_pdf_textlayer.load_pipeline",
                      side_effect=RuntimeError("stop after ordering check")),
            ):
                with self.assertRaisesRegex(RuntimeError, "ordering check"):
                    run(pdf, model, root / "out", device="cuda:0")
        self.assertEqual(order, [("device", "cuda:0")])


def register_font() -> str:
    """The same font the pipeline embeds, registered once for these tests."""
    name = "UgariticTextLayerTest"
    if name not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(name, str(choose_font(None))))
    return name


def word_boxes(pdf_bytes: bytes):
    """Every drawn text run, as (x, y) in page points, read back out."""
    import re
    with pikepdf.open(io.BytesIO(pdf_bytes)) as pdf:
        content = pikepdf.Page(pdf.pages[0]).obj.Contents.read_bytes().decode(
            "latin-1", "replace")
    return [(float(m.group(1)), float(m.group(2)))
            for m in re.finditer(r"1 0 0 1 ([-\d.]+) ([-\d.]+) Tm", content)]


class OverlayGeometryTests(unittest.TestCase):
    """A turned page must carry its text along the printed direction."""

    def setUp(self) -> None:
        self.font = register_font()
        # One line near the top-left of a landscape frame 3508 x 2481 px.
        self.lines = [{
            "text": "alpha", "bbox": (100.0, 2300.0, 400.0, 2400.0),
            "baseline": 2320.0, "size": 60.0, "words": [],
        }]

    def test_an_upright_page_draws_along_the_x_axis(self) -> None:
        drawn = layer.overlay_for(self.lines, (3508, 2481), A4, self.font, 0)
        positions = word_boxes(drawn)
        self.assertTrue(positions, "nothing was drawn")

    def test_a_turned_overlay_is_still_the_shape_of_the_sheet(self) -> None:
        """The frame turns; the page does not.

        The overlay is stamped onto a portrait sheet, so it must itself be
        portrait. Swapping the page size instead of the coordinate frame
        produces a landscape overlay that pikepdf then scales to fit, which
        moves every word and is invisible in the return value.
        """
        turned = layer.overlay_for(self.lines, (3508, 2481), A4, self.font, -90)
        with pikepdf.open(io.BytesIO(turned)) as pdf:
            box = [float(v) for v in pdf.pages[0].mediabox]
        self.assertAlmostEqual(box[2] - box[0], A4[0], places=2)
        self.assertAlmostEqual(box[3] - box[1], A4[1], places=2)

    def test_the_turn_changes_where_the_text_is_drawn(self) -> None:
        upright = word_boxes(layer.overlay_for(
            self.lines, (3508, 2481), A4, self.font, 0))
        turned = word_boxes(layer.overlay_for(
            self.lines, (3508, 2481), A4, self.font, -90))
        self.assertTrue(upright and turned)
        self.assertNotEqual(upright, turned)

    def test_the_turn_is_recorded_in_the_page_content(self) -> None:
        plain = layer.overlay_for(self.lines, (3508, 2481), A4, self.font, 0)
        turned = layer.overlay_for(self.lines, (3508, 2481), A4, self.font, -90)
        with pikepdf.open(io.BytesIO(turned)) as pdf:
            content = pikepdf.Page(pdf.pages[0]).obj.Contents.read_bytes()
        # A quarter turn writes cos/sin of 90 degrees into the matrix.
        self.assertIn(b"0 1 -1 0", content.replace(b"\n", b" "))
        self.assertNotIn(b"0 1 -1 0", plain.replace(b"\n", b" "))


class ChunkPageTests(unittest.TestCase):
    """A chunk must write its own pages and no others."""

    def make_book(self, path: Path, pages: int) -> None:
        pdf = canvas.Canvas(str(path), pagesize=A4)
        for number in range(pages):
            pdf.setFont("Helvetica", 24)
            pdf.drawString(72, 700, f"page {number + 1}")
            pdf.showPage()
        pdf.save()

    def test_a_middle_chunk_carries_only_its_own_pages(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            book = Path(temp) / "book.pdf"
            out = Path(temp) / "chunk.pdf"
            self.make_book(book, 10)
            font = register_font()
            pages = [([], (3508, 2481), 0) for _ in range(3)]
            result = layer.apply_layout(book, pages, out, font,
                                        first_page=4, last_page=6)
            self.assertEqual(result["pages"], 3)
            with pikepdf.open(out) as written:
                self.assertEqual(len(written.pages), 3)

    def test_a_whole_book_run_keeps_every_page(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            book = Path(temp) / "book.pdf"
            out = Path(temp) / "all.pdf"
            self.make_book(book, 4)
            font = register_font()
            pages = [([], (3508, 2481), 0) for _ in range(4)]
            result = layer.apply_layout(book, pages, out, font)
            self.assertEqual(result["pages"], 4)

    def test_pdf_rotation_is_flattened_into_the_recognition_frame(self) -> None:
        """Poppler's landscape coordinates must land on a landscape page.

        A /Rotate 90 page still has a portrait MediaBox. Scaling the landscape
        OCR frame into that raw box turns word selections into displaced
        vertical strips. Flattening /Rotate first makes the page geometry match
        the image Poppler supplied to recognition.
        """
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            book = Path(temp) / "book.pdf"
            out = Path(temp) / "out.pdf"
            with pikepdf.Pdf.new() as pdf:
                page = pdf.add_blank_page(page_size=(100, 200))
                page.obj.Rotate = 90
                pdf.save(book)
            font = register_font()
            lines = [{
                "text": "alpha", "bbox": (20.0, 50.0, 80.0, 70.0),
                "baseline": 55.0, "size": 10.0, "words": [],
            }]
            layer.apply_layout(book, [(lines, (200, 100), 0)], out, font)

            with pikepdf.open(out) as written:
                page = written.pages[0]
                box = [float(value) for value in page.mediabox]
                self.assertEqual(int(page.obj.get("/Rotate", 0)), 0)
                self.assertAlmostEqual(box[2] - box[0], 200.0)
                self.assertAlmostEqual(box[3] - box[1], 100.0)
            from pdfminer.high_level import extract_text
            self.assertIn("alpha", extract_text(out))


if __name__ == "__main__":
    unittest.main()
