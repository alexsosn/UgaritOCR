"""Paths, filesystem policy, and defaults for the Ugaritic OCR MCP server."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
JOBS_DIR = REPO_ROOT / "artifacts" / "mcp-jobs"

DEFAULT_MODEL_ENV = "UGARITIC_OCR_DEFAULT_MODEL"
ALLOWED_ROOTS_ENV = "UGARITIC_OCR_ALLOWED_ROOTS"
DEVICE_ENV = "UGARITIC_OCR_DEVICE"
GITHUB_REPO_ENV = "UGARITIC_OCR_GITHUB_REPO"
CACHE_DIR_ENV = "UGARITIC_OCR_CACHE_DIR"

#: Checked in order; the first non-empty value is used to authenticate to GitHub.
GITHUB_TOKEN_ENVS = ("UGARITIC_OCR_GITHUB_TOKEN", "GITHUB_TOKEN")

#: Repository whose releases carry published checkpoints.
DEFAULT_GITHUB_REPO = "alexsosn/UgaritOCR"

DEFAULT_DPI = 350
DEFAULT_BOTTOM_PADDING = 12
MAX_PAGES_PER_JOB = 200

#: Roughly how long one page takes on CPU. Used only to set caller expectations.
SECONDS_PER_PAGE_ESTIMATE = 75


def default_device() -> str:
    """Torch device for recognition; override with UGARITIC_OCR_DEVICE."""
    return os.environ.get(DEVICE_ENV, "cpu")


def github_repo() -> str:
    """``owner/name`` of the repository whose releases publish checkpoints."""
    configured = os.environ.get(GITHUB_REPO_ENV, "").strip()
    slug = configured or DEFAULT_GITHUB_REPO
    if slug.count("/") != 1 or not all(slug.split("/")):
        raise ValueError(f"{GITHUB_REPO_ENV} must be 'owner/name', got '{slug}'.")
    return slug


def cache_dir() -> Path:
    """Where downloaded checkpoints are stored.

    Defaults to the XDG cache location so models survive a clone being deleted
    and are shared between checkouts.
    """
    configured = os.environ.get(CACHE_DIR_ENV, "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(base).expanduser() if base else Path.home() / ".cache"
    return (root / "ugaritic-ocr" / "models").resolve()


def allowed_roots() -> list[Path]:
    """Directories that input files may be read from.

    Defaults to the user's home directory. Set UGARITIC_OCR_ALLOWED_ROOTS to a
    colon-separated list to narrow or widen this. The repository itself is
    always permitted so bundled models and fixtures stay reachable.
    """
    configured = os.environ.get(ALLOWED_ROOTS_ENV, "").strip()
    if configured:
        roots = [
            Path(part).expanduser().resolve()
            for part in configured.split(os.pathsep)
            if part
        ]
    else:
        roots = [Path.home().resolve()]
    if REPO_ROOT not in roots:
        roots.append(REPO_ROOT)
    return roots


class PathNotAllowedError(ValueError):
    """Raised when a requested path falls outside the configured roots."""


def resolve_input_path(raw: str, *, must_be_file: bool = True) -> Path:
    """Resolve a caller-supplied path and confirm it sits inside an allowed root.

    Symlinks are resolved before the check, so a link pointing out of the
    allowed tree is rejected rather than followed.
    """
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (Path.cwd() / candidate).resolve()
    else:
        candidate = candidate.resolve()

    roots = allowed_roots()
    if not any(candidate == root or root in candidate.parents for root in roots):
        listed = ", ".join(str(root) for root in roots)
        raise PathNotAllowedError(
            f"Path {candidate} is outside the allowed roots ({listed}). "
            f"Set {ALLOWED_ROOTS_ENV} to grant access to another directory."
        )
    if must_be_file and not candidate.is_file():
        raise FileNotFoundError(f"No such file: {candidate}")
    return candidate
