"""Choosing which way up a page goes, and placing text on a turned one.

These use stub segmentations rather than the segmenter, so they run in
milliseconds and without a model: what is under test is the decision, not
kraken.
"""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import ocr_pdf_range as core


def box(width: int, height: int):
    """A stub line whose boundary is a rectangle of the given shape."""
    return SimpleNamespace(
        boundary=[(0, 0), (width, 0), (width, height), (0, height)],
        baseline=[(0, int(height * 0.8)), (width, int(height * 0.8))],
    )


def segmentation(*shapes):
    return SimpleNamespace(lines=[box(w, h) for w, h in shapes])


class LineShapeTests(unittest.TestCase):
    def test_a_line_wider_than_tall_counts_as_horizontal(self) -> None:
        self.assertEqual(core.horizontal_lines(segmentation((700, 120))), 1)

    def test_a_line_taller_than_wide_does_not(self) -> None:
        self.assertEqual(core.horizontal_lines(segmentation((120, 700))), 0)

    def test_vertical_share_is_the_complement(self) -> None:
        page = segmentation((700, 120), (700, 120), (120, 700), (120, 700))
        self.assertAlmostEqual(core.vertical_share(page), 0.5)

    def test_an_empty_page_is_not_treated_as_sideways(self) -> None:
        self.assertEqual(core.vertical_share(segmentation()), 0.0)


class UprightPageTests(unittest.TestCase):
    """upright_page must choose by measuring, and must not turn a good page."""

    def setUp(self) -> None:
        self._real_segment = core.blla.segment
        self.segmented = []

    def tearDown(self) -> None:
        core.blla.segment = self._real_segment

    def install(self, by_size):
        """Answer with a stub segmentation chosen by the image's shape."""
        def fake(image, model=None, device=None):
            self.segmented.append(image.size)
            return by_size[image.size]
        core.blla.segment = fake

    def test_an_upright_page_is_left_alone_and_segmented_once(self) -> None:
        from PIL import Image
        page = Image.new("L", (2481, 3508), 255)
        self.install({(2481, 3508): segmentation((700, 120), (700, 120))})
        image, _, turn = core.upright_page(page, None, "cpu")
        self.assertEqual(turn, 0)
        self.assertIs(image, page)
        # The cheap case must stay cheap: no speculative extra segmentation.
        self.assertEqual(len(self.segmented), 1)

    def test_a_sideways_page_is_turned_towards_more_horizontal_lines(self) -> None:
        from PIL import Image
        page = Image.new("L", (2481, 3508), 255)
        self.install({
            # As printed the segmenter both turns and breaks the lines.
            (2481, 3508): segmentation((117, 48), (106, 296), (76, 63), (56, 132)),
            # Turned either way it recovers six clean lines.
            (3508, 2481): segmentation(*[(700, 120)] * 6),
        })
        _, chosen, turn = core.upright_page(page, None, "cpu")
        self.assertEqual(turn, -90)
        self.assertEqual(core.horizontal_lines(chosen), 6)

    def test_a_turn_that_does_not_help_is_not_taken(self) -> None:
        from PIL import Image
        page = Image.new("L", (2481, 3508), 255)
        self.install({
            (2481, 3508): segmentation((120, 700), (120, 700), (700, 120)),
            (3508, 2481): segmentation((120, 700), (120, 700), (120, 700)),
        })
        _, _, turn = core.upright_page(page, None, "cpu")
        self.assertEqual(turn, 0)


if __name__ == "__main__":
    unittest.main()
