"""OCR execution.

The recognition logic lives in ``scripts/ocr_pdf_range.py`` and is reused here
rather than reimplemented, so the MCP server and the CLI cannot drift apart.
Kraken and Torch are imported lazily: loading them costs several seconds, and a
server that only answers ``ugaritic_list_models`` should not pay for it.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from .config import REPO_ROOT

_PIPELINE_SCRIPT = REPO_ROOT / "scripts" / "ocr_pdf_range.py"

_module_lock = threading.Lock()
_pipeline_module: ModuleType | None = None


def pipeline() -> ModuleType:
    """Load ``scripts/ocr_pdf_range.py`` as a module, once per process."""
    global _pipeline_module
    with _module_lock:
        if _pipeline_module is not None:
            return _pipeline_module
        if not _PIPELINE_SCRIPT.is_file():
            raise FileNotFoundError(
                f"Expected the OCR pipeline at {_PIPELINE_SCRIPT}. "
                "The MCP server must run from inside the ugaritic_ocr repository."
            )
        spec = importlib.util.spec_from_file_location(
            "ugaritic_ocr_pipeline", _PIPELINE_SCRIPT
        )
        if spec is None or spec.loader is None:
            raise ImportError(
                f"Could not load the OCR pipeline from {_PIPELINE_SCRIPT}"
            )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _pipeline_module = module
        return module


def require_poppler() -> None:
    """Both rendering and page counting shell out to poppler."""
    missing = [tool for tool in ("pdftoppm", "pdfinfo") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"Missing required poppler tools on PATH: {', '.join(missing)}. "
            "Install poppler (macOS: 'brew install poppler')."
        )


def pdf_page_count(pdf: Path) -> int:
    """Total pages in a PDF, via ``pdfinfo``."""
    require_poppler()
    result = subprocess.run(
        ["pdfinfo", str(pdf)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"pdfinfo could not read {pdf.name}: {result.stderr.strip()}"
        )
    for line in result.stdout.splitlines():
        if line.startswith("Pages:"):
            return int(line.split(":", 1)[1].strip())
    raise RuntimeError(f"pdfinfo reported no page count for {pdf.name}")


class Recognizer:
    """A loaded segmenter plus recognition model, reusable across pages."""

    def __init__(self, model_path: Path, device: str) -> None:
        module = pipeline()
        from kraken import blla  # noqa: PLC0415 - deliberately deferred
        from kraken.lib.models import load_any  # noqa: PLC0415
        from kraken.lib.vgsl import TorchVGSLModel  # noqa: PLC0415

        self._module = module
        self._device = device
        self._recognizer = load_any(str(model_path), device=device)
        segmenter_path = Path(blla.__file__).with_name("blla.mlmodel")
        self._segmenter = TorchVGSLModel.load_model(segmenter_path)

    def read_image(
        self, image_path: Path, bottom_padding: int
    ) -> tuple[list[str], int]:
        """Recognize one page image. Returns its lines and the segment count."""
        return self._module.recognize_page(
            image_path,
            self._segmenter,
            self._recognizer,
            self._device,
            bottom_padding,
            None,
        )


def render_pages(
    pdf: Path, render_dir: Path, first_page: int, last_page: int, dpi: int
) -> None:
    """Rasterize a PDF page range to greyscale PNGs."""
    require_poppler()
    pipeline().render_pages(pdf, render_dir, first_page, last_page, dpi)


def find_rendered_page(render_dir: Path, page_number: int) -> Path:
    return pipeline().find_rendered_page(render_dir, page_number)


def ocr_pdf_range(
    *,
    pdf: Path,
    model_path: Path,
    first_page: int,
    last_page: int,
    dpi: int,
    bottom_padding: int,
    device: str,
    work_dir: Path,
    on_page: Callable[[int, int, dict[str, Any]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """OCR a PDF page range, reporting progress and honouring cancellation.

    ``on_page`` is called after each page with (completed, total, page_metrics).
    ``should_cancel`` is polled between pages; when it returns True the run stops
    and the partial result is returned with ``cancelled`` set.
    """
    render_dir = work_dir / "rendered"
    pages_dir = work_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    render_pages(pdf, render_dir, first_page, last_page, dpi)
    recognizer = Recognizer(model_path, device)

    total = last_page - first_page + 1
    page_texts: list[str] = []
    metrics: list[dict[str, Any]] = []
    cancelled = False

    try:
        for index, page_number in enumerate(range(first_page, last_page + 1), start=1):
            if should_cancel is not None and should_cancel():
                cancelled = True
                break
            image_path = find_rendered_page(render_dir, page_number)
            lines, segment_count = recognizer.read_image(image_path, bottom_padding)
            text = "\n".join(lines).strip()
            (pages_dir / f"page-{page_number:04d}.txt").write_text(
                text + "\n", encoding="utf-8"
            )
            page_texts.append(text)
            page_metrics = {
                "pdf_page": page_number,
                "segment_count": segment_count,
                "output_line_count": len(lines),
                "character_count": len(text),
            }
            metrics.append(page_metrics)
            if on_page is not None:
                on_page(index, total, page_metrics)
    finally:
        shutil.rmtree(render_dir, ignore_errors=True)

    combined = "\n\f\n".join(page_texts).strip()
    last_completed = metrics[-1]["pdf_page"] if metrics else None
    text_path = (
        work_dir / f"pages-{first_page:04d}-{last_completed or first_page:04d}.txt"
    )
    text_path.write_text(combined + "\n", encoding="utf-8")

    return {
        "text": combined,
        "text_path": str(text_path),
        "pages": metrics,
        "pages_completed": len(metrics),
        "pages_requested": total,
        "cancelled": cancelled,
    }


def ocr_image(
    *,
    image: Path,
    model_path: Path,
    bottom_padding: int,
    device: str,
) -> dict[str, Any]:
    """OCR a single page image that has already been rendered."""
    recognizer = Recognizer(model_path, device)
    lines, segment_count = recognizer.read_image(image, bottom_padding)
    text = "\n".join(lines).strip()
    return {
        "text": text,
        "segment_count": segment_count,
        "output_line_count": len(lines),
        "character_count": len(text),
    }


_TEXTLAYER_SCRIPT = REPO_ROOT / "scripts" / "ocr_pdf_textlayer.py"
_textlayer_lock = threading.Lock()
_textlayer_module: ModuleType | None = None


def textlayer() -> ModuleType:
    """Load ``scripts/ocr_pdf_textlayer.py`` once, for the same no-drift reason."""
    global _textlayer_module
    with _textlayer_lock:
        if _textlayer_module is not None:
            return _textlayer_module
        if not _TEXTLAYER_SCRIPT.is_file():
            raise FileNotFoundError(
                f"Expected the text-layer pipeline at {_TEXTLAYER_SCRIPT}. "
                "The MCP server must run from inside the ugaritic_ocr repository."
            )
        spec = importlib.util.spec_from_file_location(
            "ugaritic_ocr_textlayer", _TEXTLAYER_SCRIPT
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        assert spec.loader is not None
        spec.loader.exec_module(module)
        _textlayer_module = module
        return module


def ocr_pdf_textlayer(
    *,
    pdf: Path,
    model_path: Path,
    output_dir: Path,
    first_page: int,
    last_page: int | None,
    dpi: int,
    bottom_padding: int,
    device: str,
    on_page: Callable[[int, int, dict[str, Any]], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Re-OCR a PDF into a searchable PDF plus a text file."""
    require_poppler()
    return textlayer().run(
        pdf=pdf,
        model=model_path,
        output_dir=output_dir,
        first_page=first_page,
        last_page=last_page,
        dpi=dpi,
        device=device,
        bottom_padding=bottom_padding,
        on_page=on_page,
        should_cancel=should_cancel,
    )
