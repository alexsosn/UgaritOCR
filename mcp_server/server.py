#!/usr/bin/env python3
"""MCP server exposing the Ugaritological Kraken OCR pipeline.

The recognition model is a CATMuS-print checkpoint fine-tuned on Ugaritological
transliteration and pointed Hebrew. It reads *printed Latin-script
transliteration with diacritics* — the script used in Ugaritic grammars,
lexica, and editions. It does not read alphabetic cuneiform from tablet
photographs.
"""

from __future__ import annotations

import json
from enum import Enum
from typing import Any

from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .catalog import ModelEntry, list_models, resolve_model
from .config import (
    DEFAULT_BOTTOM_PADDING,
    DEFAULT_DPI,
    MAX_PAGES_PER_JOB,
    SECONDS_PER_PAGE_ESTIMATE,
    PathNotAllowedError,
    default_device,
    github_repo,
    resolve_input_path,
)
from .engine import ocr_image as run_ocr_image
from .engine import ocr_pdf_range, ocr_pdf_textlayer, pdf_page_count
from .jobs import REGISTRY, Job, JobState
from .releases import ReleaseError, download_model, list_releases

mcp = MCPServer(
    name="ugaritic_ocr",
    version="0.1.0",
    instructions=(
        "OCR for printed Ugaritological transliteration (Latin script with "
        "diacritics such as ṣ, š, ḫ, ṯ, ʿ, ʾ), not for cuneiform tablet images.\n\n"
        "How well it reads depends on the page: clean printed transliteration "
        "is what it is built for. Check the output against the image before "
        "quoting it.\n\n"
        "PDF recognition runs about a page per minute, so ugaritic_ocr_pdf queues "
        "a job and returns a job_id. Poll ugaritic_job_status, then fetch text "
        "with ugaritic_job_result.\n\n"
        "Checkpoints are distributed as GitHub release assets rather than tracked "
        "in the repository. If ugaritic_list_models finds nothing usable, call "
        "ugaritic_list_releases and then ugaritic_download_model."
    ),
)


class ResponseFormat(str, Enum):
    """Output format for tool responses."""

    MARKDOWN = "markdown"
    JSON = "json"


class _Base(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True, validate_assignment=True, extra="forbid"
    )


def _fmt(
    payload: dict[str, Any] | list[Any], fmt: ResponseFormat, markdown: str
) -> str:
    """Render a result either as JSON or as the supplied markdown."""
    if fmt is ResponseFormat.JSON:
        return json.dumps(payload, ensure_ascii=False, indent=2)
    return markdown


def _error(message: str) -> str:
    return f"Error: {message}"


def _model_markdown(entry: ModelEntry, *, is_default: bool) -> list[str]:
    label = f"## {entry.name}" + ("  *(default)*" if is_default else "")
    lines = [label]
    origin = f"release `{entry.tag}`" if entry.source == "release" else "local build"
    lines.append(f"- Source: {origin}")
    if entry.is_base_model:
        lines.append(
            "- Transfer-learning base model, not fine-tuned for Ugaritological text."
        )
    lines.append("")



# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #


class ListModelsInput(_Base):
    """Input model for checkpoint inventory."""

    evaluated_only: bool = Field(
        default=False,
        description="Return only checkpoints that have a published evaluation report.",
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="'markdown' for a readable table, 'json' for machine-readable records.",
    )


@mcp.tool(
    name="ugaritic_list_models",
    annotations=ToolAnnotations(
        title="List Ugaritic OCR Checkpoints",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ugaritic_list_models(params: ListModelsInput) -> str:
    """List the Kraken recognition checkpoints available to this server.

    Call this to see what can be used and which one is the default: local files
    and anything downloaded from a release, newest first.

    Args:
        params (ListModelsInput): Validated parameters containing:
            - evaluated_only (bool): Skip checkpoints with no evaluation report.
            - response_format (ResponseFormat): 'markdown' or 'json'.

    Returns:
        str: Checkpoint inventory. JSON schema:
        {
            "default_model": str,          # checkpoint used when none is named
            "count": int,
            "models": [
                {
                    "name": str,           # e.g. "ugaritic_46"
                    "path": str,
                    "size_bytes": int,
                    "checkpoint_number": int | null,
                    "is_base_model": bool,
                    "evaluated": bool
                }
            ]
        }

    Examples:
        - Use when: "Which OCR model is available, and which is the default?"
        - Use when: a checkpoint name has to be passed to another tool.
        - Don't use when: you want to OCR something (use ugaritic_ocr_pdf).
    """
    try:
        entries = list_models()
        if not entries:
            return _error("No .mlmodel checkpoints found. Train a model first.")
        default = resolve_model(None)
        if params.evaluated_only:
            entries = [entry for entry in entries if entry.evaluated]
            if not entries:
                return _error(
                    "No evaluated checkpoints. Re-run with evaluated_only=false."
                )

        payload = {
            "default_model": default.name,
            "count": len(entries),
            "models": [entry.as_dict() for entry in entries],
        }
        lines = [
            "# Ugaritic OCR checkpoints",
            "",
            f"Default: **{default.name}**  ·  {len(entries)} checkpoint(s) available",
            "",
            "Built for printed transliteration in Latin script, not for "
            "photographs of tablets.",
            "",
        ]
        for entry in entries:
            lines.extend(_model_markdown(entry, is_default=entry.name == default.name))
        return _fmt(payload, params.response_format, "\n".join(lines).rstrip())
    except (FileNotFoundError, OSError) as exc:
        return _error(str(exc))


# --------------------------------------------------------------------------- #
# Published checkpoints
# --------------------------------------------------------------------------- #


class ListReleasesInput(_Base):
    """Input model for listing published checkpoint releases."""

    limit: int = Field(
        default=30, description="Maximum releases to return.", ge=1, le=100
    )
    include_prereleases: bool = Field(
        default=False, description="Include releases marked as prerelease."
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="'markdown' for a readable list, 'json' for machine-readable records.",
    )


@mcp.tool(
    name="ugaritic_list_releases",
    annotations=ToolAnnotations(
        title="List Published Checkpoint Releases",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
async def ugaritic_list_releases(params: ListReleasesInput) -> str:
    """List checkpoint versions published as GitHub releases.

    Checkpoints are too large for git, so published versions ship as release
    assets with their evaluation metrics alongside. Use this to discover which
    versions exist, then ugaritic_download_model to fetch one.

    Authentication, when the repository is private: the server reuses the
    GitHub CLI's token if 'gh auth login' has been run, otherwise reads
    UGARITIC_OCR_GITHUB_TOKEN or GITHUB_TOKEN.

    Args:
        params (ListReleasesInput): Validated parameters containing:
            - limit (int): Maximum releases to return, 1-100 (default 30).
            - include_prereleases (bool): Include prereleases (default False).
            - response_format (ResponseFormat): 'markdown' or 'json'.

    Returns:
        str: Available releases, newest first. JSON schema:
        {
            "repository": str,           # "owner/name"
            "count": int,
            "releases": [
                {
                    "tag": str,              # e.g. "v1.2.0"
                    "name": str,
                    "published_at": str | null,
                    "prerelease": bool,
                    "models": [{"name": str, "size_bytes": int}],
                    "has_checksums": bool    # a SHA256SUMS asset is attached
                }
            ]
        }

        Error response: "Error: <message>"

    Examples:
        - Use when: "Which model versions are available to download?"
        - Use when: pinning an analysis to a specific published checkpoint.
        - Don't use when: you only need what is already on disk (use ugaritic_list_models).
    """
    try:
        releases = await list_releases(limit=params.limit)
        if not params.include_prereleases:
            releases = [release for release in releases if not release.prerelease]
        payload = {
            "repository": github_repo(),
            "count": len(releases),
            "releases": [release.as_dict() for release in releases],
        }
        if not releases:
            return _fmt(
                payload,
                params.response_format,
                f"No published checkpoint releases in **{github_repo()}** yet.",
            )
        lines = [f"# Published checkpoints · {github_repo()}", ""]
        for release in releases:
            flag = " *(prerelease)*" if release.prerelease else ""
            lines.append(f"## {release.tag}{flag}")
            if release.published_at:
                lines.append(f"- Published: {release.published_at}")
            names = ", ".join(asset.model_name for asset in release.model_assets)
            lines.append(f"- Checkpoints: {names}")
            lines.append(
                f"- Checksums: {'yes' if release.asset_named('SHA256SUMS') else 'no'}"
            )
            lines.append("")
        return _fmt(payload, params.response_format, "\n".join(lines).rstrip())
    except (ReleaseError, ValueError) as exc:
        return _error(str(exc))


class DownloadModelInput(_Base):
    """Input model for fetching a published checkpoint."""

    model: str = Field(
        ...,
        description="Checkpoint name as listed by ugaritic_list_releases, e.g. 'ugaritic_46'.",
        min_length=1,
    )
    tag: str = Field(
        default="latest",
        description="Release tag to take it from, or 'latest' for the newest release.",
        min_length=1,
    )
    force: bool = Field(
        default=False, description="Re-download even when a cached copy exists."
    )


@mcp.tool(
    name="ugaritic_download_model",
    annotations=ToolAnnotations(
        title="Download a Published Checkpoint",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=True,
    ),
)
async def ugaritic_download_model(params: DownloadModelInput) -> str:
    """Download a checkpoint from a GitHub release into the local cache.

    When the release attaches a SHA256SUMS
    asset the download is verified against it and discarded on mismatch.

    A cached copy is reused unless force is set, so calling this repeatedly is
    cheap. Once downloaded, pass the checkpoint name to any OCR tool's `model`
    argument.

    Args:
        params (DownloadModelInput): Validated parameters containing:
            - model (str): Checkpoint name, e.g. 'ugaritic_46'.
            - tag (str): Release tag, or 'latest' (default).
            - force (bool): Re-download over a cached copy (default False).

    Returns:
        str: JSON result:
        {
            "model": str,
            "tag": str,                      # the release it came from
            "model_path": str,               # cached location
            "metrics_path": str | null,
            "metrics": object | null,        # parsed metrics sidecar
            "size_bytes": int,
            "reused_cache": bool,            # true when nothing was fetched
            "checksum_verified": bool | null # null when no SHA256SUMS asset
        }

        Error response: "Error: <message>"

    Examples:
        - Use when: "Download model ugaritic_46 and OCR with it."
        - Use when: reproducing an analysis against a pinned release tag.

    Error Handling:
        - "Error: Repository ... is private and ..." — run 'gh auth login'.
        - "Error: Release ... has no checkpoint" — the message lists what it does have.
        - "Error: Checksum mismatch" — the file was discarded; retry or report it.
    """
    try:
        result = await download_model(
            model=params.model, tag=params.tag, force=params.force
        )
        return json.dumps(result, ensure_ascii=False, indent=2)
    except (ReleaseError, ValueError) as exc:
        return _error(str(exc))


# --------------------------------------------------------------------------- #
# PDF recognition
# --------------------------------------------------------------------------- #


class OcrPdfInput(_Base):
    """Input model for queuing OCR over a PDF page range."""

    pdf_path: str = Field(
        ...,
        description="Absolute path to the PDF, e.g. '~/scans/grammar.pdf' fully expanded.",
        min_length=1,
    )
    first_page: int = Field(
        ...,
        description="First PDF page to read, 1-based. This is the physical page in the "
        "file, which often differs from the printed page number.",
        ge=1,
    )
    last_page: int | None = Field(
        default=None,
        description="Last PDF page to read, inclusive. Defaults to first_page (single page).",
        ge=1,
    )
    model: str | None = Field(
        default=None,
        description="Checkpoint name, e.g. 'ugaritic_46'. Defaults to the newest fine-tuned one.",
    )
    dpi: int = Field(
        default=DEFAULT_DPI,
        description="Rasterization DPI. 350 suits most printed scholarly books.",
        ge=72,
        le=1200,
    )
    bottom_padding: int = Field(
        default=DEFAULT_BOTTOM_PADDING,
        description="Pixels added below each line polygon so subscript diacritics survive.",
        ge=0,
        le=200,
    )

    @model_validator(mode="after")
    def _check_range(self) -> "OcrPdfInput":
        if self.last_page is None:
            self.last_page = self.first_page
        if self.last_page < self.first_page:
            raise ValueError("last_page must be greater than or equal to first_page")
        span = self.last_page - self.first_page + 1
        if span > MAX_PAGES_PER_JOB:
            raise ValueError(
                f"Requested {span} pages; the per-job limit is {MAX_PAGES_PER_JOB}. "
                "Split the range across several jobs."
            )
        return self


@mcp.tool(
    name="ugaritic_ocr_pdf",
    annotations=ToolAnnotations(
        title="Queue OCR of a PDF Page Range",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
async def ugaritic_ocr_pdf(params: OcrPdfInput) -> str:
    """Queue OCR of a PDF page range and return a job handle.

    Recognition takes roughly a minute per page on CPU, so this returns
    immediately with a job_id rather than blocking. Poll ugaritic_job_status
    until state is 'completed', then call ugaritic_job_result for the text.

    Reads printed Latin-script Ugaritological transliteration. Pointing it at
    photographs of cuneiform tablets will produce nonsense.

    Args:
        params (OcrPdfInput): Validated parameters containing:
            - pdf_path (str): Absolute path to the PDF.
            - first_page (int): First PDF page, 1-based.
            - last_page (int | None): Last page inclusive; defaults to first_page.
            - model (str | None): Checkpoint name; defaults to newest fine-tuned.
            - dpi (int): Rasterization DPI, 72-1200 (default 350).
            - bottom_padding (int): Extra pixels below each line, 0-200 (default 12).

    Returns:
        str: JSON job handle:
        {
            "job_id": str,               # pass to ugaritic_job_status / _result
            "state": str,                # "queued"
            "pages_requested": int,
            "model": str,
            "estimated_seconds": int,    # rough, CPU-bound
            "next_step": str
        }

        Error response: "Error: <message>"

    Examples:
        - Use when: "OCR pages 300-305 of the dissertation."
        - Use when: the transliteration in a PDF's embedded text layer is garbled.
        - Don't use when: you already have a rendered page image (use ugaritic_ocr_image).

    Error Handling:
        - "Error: Path ... is outside the allowed roots" — set UGARITIC_OCR_ALLOWED_ROOTS.
        - "Error: No such file" — check the path.
        - "Error: pages ... exceeds the document" — the range runs past the PDF's end.
    """
    try:
        pdf = resolve_input_path(params.pdf_path)
        entry = resolve_model(params.model)
        total_pages = pdf_page_count(pdf)
        assert params.last_page is not None  # set by the validator
        if params.last_page > total_pages:
            return _error(
                f"Requested pages {params.first_page}-{params.last_page} but "
                f"{pdf.name} has {total_pages} pages."
            )

        span = params.last_page - params.first_page + 1
        job_params = {
            "pdf_path": str(pdf),
            "first_page": params.first_page,
            "last_page": params.last_page,
            "model": entry.name,
            "dpi": params.dpi,
            "bottom_padding": params.bottom_padding,
        }

        def run(job: Job) -> dict[str, Any]:
            def on_page(completed: int, total: int, metrics: dict[str, Any]) -> None:
                job.pages_completed = completed
                job.current_page = metrics["pdf_page"]
                job.persist()

            return ocr_pdf_range(
                pdf=pdf,
                model_path=entry.path,
                first_page=params.first_page,
                last_page=params.last_page,  # type: ignore[arg-type]
                dpi=params.dpi,
                bottom_padding=params.bottom_padding,
                device=default_device(),
                work_dir=job.work_dir,
                on_page=on_page,
                should_cancel=job._cancel.is_set,
            )

        job = REGISTRY.submit(
            kind="ocr_pdf", params=job_params, pages_requested=span, run=run
        )
        return json.dumps(
            {
                "job_id": job.job_id,
                "state": job.state.value,
                "pages_requested": span,
                "model": entry.name,
                "estimated_seconds": span * SECONDS_PER_PAGE_ESTIMATE,
                "next_step": (
                    f"Poll ugaritic_job_status with job_id='{job.job_id}', then call "
                    "ugaritic_job_result when state is 'completed'."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    except (PathNotAllowedError, FileNotFoundError, RuntimeError, ValueError) as exc:
        return _error(str(exc))


class OcrPdfTextLayerInput(_Base):
    """Input model for re-OCRing a whole PDF into a searchable one."""

    pdf_path: str = Field(
        ...,
        description="Absolute path to the PDF whose text layer should be replaced.",
        min_length=1,
    )
    output_dir: str | None = Field(
        default=None,
        description="Directory for the two output files. Defaults to the job's work directory.",
    )
    first_page: int = Field(default=1, description="First PDF page, 1-based.", ge=1)
    last_page: int | None = Field(
        default=None,
        description="Last page inclusive. Defaults to the end of the document.",
        ge=1,
    )
    model: str | None = Field(
        default=None,
        description="Checkpoint name; defaults to the newest fine-tuned one.",
    )
    dpi: int = Field(
        default=300,
        description="Rasterization DPI. Also the resolution of the rebuilt pages.",
        ge=72,
        le=1200,
    )
    bottom_padding: int = Field(
        default=DEFAULT_BOTTOM_PADDING,
        description="Pixels added below each line polygon so subscript diacritics survive.",
        ge=0,
        le=200,
    )


@mcp.tool(
    name="ugaritic_ocr_pdf_textlayer",
    annotations=ToolAnnotations(
        title="Re-OCR a PDF into a Searchable One",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=False,
        open_world_hint=False,
    ),
)
async def ugaritic_ocr_pdf_textlayer(params: OcrPdfTextLayerInput) -> str:
    """Queue a re-OCR of a PDF, producing a searchable PDF and a text file.

    For reading and searching a book whose own text layer is wrong. Two files
    come out and nothing else: <stem>.ocr.pdf, whose pages carry an invisible
    text layer from this model, and <stem>.ocr.txt with the same text. No line
    crops and no side files.

    The pages are rebuilt as images, which is what removes the old text layer.
    A search would otherwise match both layers at once. Vector text in a
    born-digital PDF is rasterized as a side effect; for those, the embedded
    text is usually already correct and this tool is not needed.

    Recognition takes roughly a minute per page on CPU, so this returns a
    job_id. Poll ugaritic_job_status, then ugaritic_job_result.

    Args:
        params (OcrPdfTextLayerInput): Validated parameters containing:
            - pdf_path (str): Absolute path to the PDF.
            - output_dir (str | None): Where to write; defaults to the job directory.
            - first_page (int), last_page (int | None): Page range; default whole document.
            - model (str | None): Checkpoint name; defaults to newest fine-tuned.
            - dpi (int): Rasterization DPI, 72-1200 (default 300).
            - bottom_padding (int): Extra pixels below each line, 0-200.

    Returns:
        str: JSON job handle:
        {
            "job_id": str,
            "state": str,
            "pages_requested": int,
            "model": str,
            "estimated_seconds": int,
            "next_step": str
        }

        Error response: "Error: <message>"

    Examples:
        - Use when: "make this scanned grammar searchable with the Ugaritic model".
        - Use when: a PDF's own OCR mangles the transliteration diacritics.
        - Don't use when: you already have a page image (use ugaritic_ocr_image).

    Error Handling:
        - "Error: Path ... is outside the allowed roots" — set UGARITIC_OCR_ALLOWED_ROOTS.
        - "Error: No wide-coverage font found" — install DejaVu Sans or pass one.
        - A font missing a character is reported in the result, not silently dropped.
    """
    try:
        pdf = resolve_input_path(params.pdf_path)
        entry = resolve_model(params.model)
        total_pages = pdf_page_count(pdf)
        last_page = params.last_page or total_pages
        if last_page > total_pages:
            return _error(
                f"Requested pages {params.first_page}-{last_page} but "
                f"{pdf.name} has {total_pages} pages."
            )
        if params.first_page > last_page:
            return _error("first_page must be no greater than last_page.")
        span = last_page - params.first_page + 1
        if span > MAX_PAGES_PER_JOB:
            return _error(
                f"Requested {span} pages; the per-job limit is {MAX_PAGES_PER_JOB}."
            )
        # An output directory outside the allowed roots would let a caller write
        # anywhere, so it is checked by the same policy as the input.
        destination = (
            resolve_input_path(params.output_dir) if params.output_dir else None
        )

        job_params = {
            "pdf_path": str(pdf),
            "output_dir": str(destination) if destination else None,
            "first_page": params.first_page,
            "last_page": last_page,
            "model": entry.name,
            "dpi": params.dpi,
        }

        def run(job: Job) -> dict[str, Any]:
            def on_page(completed: int, total: int, metrics: dict[str, Any]) -> None:
                job.pages_completed = completed
                job.current_page = metrics["pdf_page"]
                job.persist()

            return ocr_pdf_textlayer(
                pdf=pdf,
                model_path=entry.path,
                output_dir=destination or job.work_dir,
                first_page=params.first_page,
                last_page=last_page,
                dpi=params.dpi,
                bottom_padding=params.bottom_padding,
                device=default_device(),
                on_page=on_page,
                should_cancel=job._cancel.is_set,
            )

        job = REGISTRY.submit(
            kind="ocr_pdf_textlayer", params=job_params, pages_requested=span, run=run
        )
        return json.dumps(
            {
                "job_id": job.job_id,
                "state": job.state.value,
                "pages_requested": span,
                "model": entry.name,
                "estimated_seconds": span * SECONDS_PER_PAGE_ESTIMATE,
                "next_step": (
                    f"Poll ugaritic_job_status with job_id='{job.job_id}', then call "
                    "ugaritic_job_result when state is 'completed'."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    except (PathNotAllowedError, FileNotFoundError, RuntimeError, ValueError) as exc:
        return _error(str(exc))


class OcrImageInput(_Base):
    """Input model for single-image recognition."""

    image_path: str = Field(
        ...,
        description="Absolute path to a page image (PNG/JPEG/TIFF).",
        min_length=1,
    )
    model: str | None = Field(
        default=None,
        description="Checkpoint name; defaults to the newest fine-tuned one.",
    )
    bottom_padding: int = Field(
        default=DEFAULT_BOTTOM_PADDING,
        description="Pixels added below each line polygon so subscript diacritics survive.",
        ge=0,
        le=200,
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="'markdown' for the text with a short header, 'json' for text plus metrics.",
    )


@mcp.tool(
    name="ugaritic_ocr_image",
    annotations=ToolAnnotations(
        title="OCR a Single Page Image",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ugaritic_ocr_image(params: OcrImageInput) -> str:
    """Recognize one already-rendered page image, synchronously.

    Runs in the calling tool invocation, typically under a minute for a single
    page. For PDFs use ugaritic_ocr_pdf, which rasterizes and queues the work.

    Args:
        params (OcrImageInput): Validated parameters containing:
            - image_path (str): Absolute path to a page image.
            - model (str | None): Checkpoint name; defaults to newest fine-tuned.
            - bottom_padding (int): Extra pixels below each line, 0-200 (default 12).
            - response_format (ResponseFormat): 'markdown' or 'json'.

    Returns:
        str: Recognized text. JSON schema:
        {
            "model": str,
            "image_path": str,
            "text": str,                 # newline-joined, NFC-normalized
            "segment_count": int,        # line polygons the segmenter found
            "output_line_count": int,    # lines after column reconstruction
            "character_count": int
        }

        Error response: "Error: <message>"

    Examples:
        - Use when: "Read this scanned page of the glossary."
        - Use when: verifying a single page before queueing a long PDF run.
        - Don't use when: the input is a PDF (use ugaritic_ocr_pdf).
    """
    try:
        image = resolve_input_path(params.image_path)
        entry = resolve_model(params.model)
        result = run_ocr_image(
            image=image,
            model_path=entry.path,
            bottom_padding=params.bottom_padding,
            device=default_device(),
        )
        payload = {"model": entry.name, "image_path": str(image), **result}
        markdown = (
            f"# OCR: {image.name}\n\n"
            f"Model **{entry.name}** · {result['output_line_count']} lines · "
            f"{result['character_count']} characters\n\n"
            f"```\n{result['text']}\n```"
        )
        return _fmt(payload, params.response_format, markdown)
    except (PathNotAllowedError, FileNotFoundError, RuntimeError, ValueError) as exc:
        return _error(str(exc))


# --------------------------------------------------------------------------- #
# Job control
# --------------------------------------------------------------------------- #


class JobIdInput(_Base):
    """Input model for tools addressing a single job."""

    job_id: str = Field(
        ..., description="Job identifier returned by ugaritic_ocr_pdf.", min_length=1
    )


@mcp.tool(
    name="ugaritic_job_status",
    annotations=ToolAnnotations(
        title="Check OCR Job Status",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ugaritic_job_status(params: JobIdInput) -> str:
    """Report progress of a queued or running OCR job.

    Deliberately excludes recognized text, which can be large; use
    ugaritic_job_result once state is 'completed'.

    Args:
        params (JobIdInput): Validated parameters containing:
            - job_id (str): Identifier from ugaritic_ocr_pdf.

    Returns:
        str: JSON status:
        {
            "job_id": str,
            "kind": str,                       # "ocr_pdf"
            "state": str,                      # queued|running|completed|failed|cancelled
            "params": object,                  # the original request
            "pages_completed": int,
            "pages_requested": int,
            "percent_complete": float | null,
            "current_page": int | null,
            "elapsed_seconds": float | null,
            "eta_seconds": int | null,
            "error": str | null,
            "character_count": int,            # present when completed
            "text_path": str                   # present when completed
        }

        Error response: "Error: Unknown job_id '<id>'"

    Examples:
        - Use when: polling after ugaritic_ocr_pdf returned a job_id.
        - Don't use when: you want the transcription (use ugaritic_job_result).
    """
    job = REGISTRY.get(params.job_id)
    if job is None:
        return _error(
            f"Unknown job_id '{params.job_id}'. Call ugaritic_list_jobs to see active jobs."
        )
    return json.dumps(job.summary(), ensure_ascii=False, indent=2)


class JobResultInput(_Base):
    """Input model for fetching recognized text, with paging for long runs."""

    job_id: str = Field(
        ..., description="Job identifier returned by ugaritic_ocr_pdf.", min_length=1
    )
    offset: int = Field(
        default=0,
        description="Page index within the job's range to start from, 0-based.",
        ge=0,
    )
    limit: int = Field(
        default=20,
        description="Maximum pages of text to return in one call.",
        ge=1,
        le=200,
    )
    response_format: ResponseFormat = Field(
        default=ResponseFormat.MARKDOWN,
        description="'markdown' for readable text, 'json' for text plus per-page metrics.",
    )


@mcp.tool(
    name="ugaritic_job_result",
    annotations=ToolAnnotations(
        title="Fetch OCR Job Text",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ugaritic_job_result(params: JobResultInput) -> str:
    """Return the recognized text of a finished OCR job, one page block at a time.

    A cancelled job still returns whatever pages completed before it stopped.

    Args:
        params (JobResultInput): Validated parameters containing:
            - job_id (str): Identifier from ugaritic_ocr_pdf.
            - offset (int): 0-based page index within the job to start from.
            - limit (int): Maximum pages to return, 1-200 (default 20).
            - response_format (ResponseFormat): 'markdown' or 'json'.

    Returns:
        str: Recognized text. JSON schema:
        {
            "job_id": str,
            "state": str,
            "total_pages": int,          # pages actually recognized
            "count": int,                # pages in this response
            "offset": int,
            "has_more": bool,
            "next_offset": int | null,
            "text_path": str,            # combined text file on disk
            "pages": [
                {
                    "pdf_page": int,
                    "text": str,
                    "segment_count": int,
                    "output_line_count": int,
                    "character_count": int
                }
            ]
        }

        Error response: "Error: <message>", including a state hint when the job
        has not finished yet.

    Examples:
        - Use when: ugaritic_job_status reports state 'completed'.
        - Use when: paging through a long chapter 20 pages at a time.
    """
    job = REGISTRY.get(params.job_id)
    if job is None:
        return _error(
            f"Unknown job_id '{params.job_id}'. Call ugaritic_list_jobs to see active jobs."
        )
    if job.state in {JobState.QUEUED, JobState.RUNNING}:
        return _error(
            f"Job '{params.job_id}' is {job.state.value} "
            f"({job.pages_completed}/{job.pages_requested} pages). "
            "Poll ugaritic_job_status until it reports 'completed'."
        )
    if job.state is JobState.FAILED:
        return _error(f"Job '{params.job_id}' failed: {job.error}")
    if not job.result:
        return _error(f"Job '{params.job_id}' produced no result.")

    page_texts = job.result.get("text", "").split("\n\f\n")
    metrics = job.result.get("pages", [])
    total = len(metrics)
    window = metrics[params.offset : params.offset + params.limit]
    pages = []
    for index, entry in enumerate(window, start=params.offset):
        pages.append(
            {**entry, "text": page_texts[index] if index < len(page_texts) else ""}
        )

    consumed = params.offset + len(window)
    payload = {
        "job_id": job.job_id,
        "state": job.state.value,
        "total_pages": total,
        "count": len(window),
        "offset": params.offset,
        "has_more": consumed < total,
        "next_offset": consumed if consumed < total else None,
        "text_path": job.result.get("text_path"),
        "pages": pages,
    }

    header = [f"# OCR result · job {job.job_id}", ""]
    if job.state is JobState.CANCELLED:
        header.append("*Job was cancelled; these are the pages that finished.*")
        header.append("")
    header.append(
        f"Model **{job.params.get('model')}** · pages {params.offset + 1}-{consumed} of {total}"
    )
    header.append("")
    for page in pages:
        header.append(f"## PDF page {page['pdf_page']}")
        header.append("")
        header.append("```")
        header.append(page["text"])
        header.append("```")
        header.append("")
    if payload["has_more"]:
        header.append(
            f"*More pages available: call again with offset={payload['next_offset']}.*"
        )
    return _fmt(payload, params.response_format, "\n".join(header).rstrip())


class ListJobsInput(_Base):
    """Input model for listing jobs."""

    state: JobState | None = Field(
        default=None,
        description="Filter by state: queued, running, completed, failed, cancelled.",
    )
    limit: int = Field(default=20, description="Maximum jobs to return.", ge=1, le=100)


@mcp.tool(
    name="ugaritic_list_jobs",
    annotations=ToolAnnotations(
        title="List OCR Jobs",
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ugaritic_list_jobs(params: ListJobsInput) -> str:
    """List OCR jobs submitted in this server session, newest first.

    Args:
        params (ListJobsInput): Validated parameters containing:
            - state (JobState | None): Optional state filter.
            - limit (int): Maximum jobs to return, 1-100 (default 20).

    Returns:
        str: JSON listing:
        {
            "count": int,
            "jobs": [ <same schema as ugaritic_job_status> ]
        }

    Examples:
        - Use when: you lost a job_id and need to find a running job.
        - Use when: checking whether anything is still queued.
    """
    jobs = REGISTRY.list(state=params.state, limit=params.limit)
    return json.dumps(
        {"count": len(jobs), "jobs": [job.summary() for job in jobs]},
        ensure_ascii=False,
        indent=2,
    )


@mcp.tool(
    name="ugaritic_cancel_job",
    annotations=ToolAnnotations(
        title="Cancel an OCR Job",
        read_only_hint=False,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    ),
)
async def ugaritic_cancel_job(params: JobIdInput) -> str:
    """Stop a queued or running OCR job after its current page.

    Pages already recognized are kept and remain readable through
    ugaritic_job_result. Cancelling a finished job is a no-op.

    Args:
        params (JobIdInput): Validated parameters containing:
            - job_id (str): Identifier from ugaritic_ocr_pdf.

    Returns:
        str: JSON status of the job after the cancellation request, using the
        same schema as ugaritic_job_status.

        Error response: "Error: Unknown job_id '<id>'"

    Examples:
        - Use when: a range was submitted by mistake.
        - Use when: enough pages have been recognized and the rest is not needed.
    """
    job = REGISTRY.cancel(params.job_id)
    if job is None:
        return _error(
            f"Unknown job_id '{params.job_id}'. Call ugaritic_list_jobs to see active jobs."
        )
    return json.dumps(job.summary(), ensure_ascii=False, indent=2)


def _route_logging_to_stderr() -> None:
    """Keep stdout clean.

    The stdio transport uses stdout for JSON-RPC frames, so any library that
    logs there corrupts the protocol. Kraken already logs to stderr via rich;
    this pins that behaviour rather than relying on it, and quiets its
    per-line INFO chatter.
    """
    import logging
    import sys

    root = logging.getLogger()
    for handler in list(root.handlers):
        stream = getattr(handler, "stream", None)
        if stream is sys.stdout:
            root.removeHandler(handler)
    if not root.handlers:
        root.addHandler(logging.StreamHandler(sys.stderr))
    for noisy in ("kraken", "PIL", "torch", "shapely", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def main() -> None:
    """Run the server over stdio."""
    _route_logging_to_stderr()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
