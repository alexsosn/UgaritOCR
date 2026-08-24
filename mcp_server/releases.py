"""Fetching recognition checkpoints from GitHub releases.

Checkpoints are too large to track in git, so published versions ship as
release assets. A release is expected to carry, per checkpoint:

    <name>.mlmodel           the Kraken recognition model

and, optionally, a ``SHA256SUMS`` asset listing ``<digest>  <filename>`` lines.
When that asset is present every download is verified against it.

Downloads land in a local cache keyed by release tag, so switching between
versions does not re-fetch.
"""

from __future__ import annotations

import asyncio
import asyncio
import hashlib
import json
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import httpx

from .config import (
    GITHUB_REPO_ENV,
    GITHUB_TOKEN_ENVS,
    cache_dir,
    github_repo,
)

GITHUB_API = "https://api.github.com"
MODEL_SUFFIX = ".mlmodel"
CHECKSUM_ASSET = "SHA256SUMS"

#: Refuse absurd downloads rather than filling the disk.
MAX_ASSET_BYTES = 512 * 1024 * 1024
_DOWNLOAD_TIMEOUT = httpx.Timeout(30.0, read=300.0)


class _Unset(Enum):
    """Sentinel distinguishing 'not looked up yet' from 'looked up, no token'."""

    SENTINEL = "sentinel"


_UNSET = _Unset.SENTINEL


class ReleaseError(RuntimeError):
    """A GitHub release could not be listed or downloaded."""


@dataclass
class Asset:
    """One file attached to a release."""

    name: str
    size_bytes: int
    download_url: str
    #: The API endpoint for this asset. A private repository will not serve the
    #: browser URL to a token -- it answers with the sign-in page instead -- so
    #: the asset has to be pulled from the API with an octet-stream Accept.
    api_url: str = ""

    @property
    def is_model(self) -> bool:
        return self.name.endswith(MODEL_SUFFIX)

    @property
    def model_name(self) -> str:
        return self.name[: -len(MODEL_SUFFIX)] if self.is_model else self.name


@dataclass
class Release:
    """A published set of checkpoints."""

    tag: str
    name: str
    published_at: str | None
    prerelease: bool
    assets: list[Asset] = field(default_factory=list)

    @property
    def model_assets(self) -> list[Asset]:
        return [asset for asset in self.assets if asset.is_model]

    def asset_named(self, name: str) -> Asset | None:
        for asset in self.assets:
            if asset.name == name:
                return asset
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "name": self.name,
            "published_at": self.published_at,
            "prerelease": self.prerelease,
            "models": [
                {"name": asset.model_name, "size_bytes": asset.size_bytes}
                for asset in self.model_assets
            ],
            "has_checksums": self.asset_named(CHECKSUM_ASSET) is not None,
        }


_gh_token_cache: str | None | _Unset = _UNSET


def _gh_cli_token() -> str | None:
    """Borrow the GitHub CLI's token, so a private repo needs no extra setup.

    Resolved once per process: ``gh auth token`` spawns a subprocess, and a
    single download makes several requests.
    """
    global _gh_token_cache
    if _gh_token_cache is not _UNSET:
        return _gh_token_cache  # type: ignore[return-value]

    _gh_token_cache = None
    if shutil.which("gh") is not None:
        try:
            result = subprocess.run(
                ["gh", "auth", "token"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if result.returncode == 0:
                _gh_token_cache = result.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            _gh_token_cache = None
    return _gh_token_cache  # type: ignore[return-value]


def reset_token_cache() -> None:
    """Forget the cached CLI token. Used by tests and after an auth failure."""
    global _gh_token_cache
    _gh_token_cache = _UNSET


def _token() -> str | None:
    """Token for GitHub requests: explicit environment first, then the gh CLI."""
    for name in GITHUB_TOKEN_ENVS:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return _gh_cli_token()


def _headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "ugaritic-ocr-mcp",
    }
    token = _token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


#: Status codes worth trying again. A gateway timing out or a service briefly
#: unavailable says nothing about the request, only about the moment: two
#: separate Kaggle runs died on a 504 from the releases API while the same
#: request answered 200 from a workstation seconds later.
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
RETRY_ATTEMPTS = 4


async def _with_retries(attempt, what: str):
    """Call an async operation again while the failure looks transient."""
    delay = 2.0
    for remaining in range(RETRY_ATTEMPTS - 1, -1, -1):
        try:
            return await attempt()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in RETRY_STATUSES or not remaining:
                raise
            reason = f"HTTP {exc.response.status_code}"
        except httpx.RequestError as exc:
            if not remaining:
                raise
            reason = type(exc).__name__
        logging.getLogger(__name__).warning(
            "%s failed (%s); %d attempt(s) left", what, reason, remaining)
        await asyncio.sleep(delay)
        delay *= 2


def _explain_http_error(exc: httpx.HTTPStatusError, repo: str) -> ReleaseError:
    status = exc.response.status_code
    if status == 404:
        hint = (
            "the request was unauthenticated"
            if _token() is None
            else "the token lacks access to it"
        )
        return ReleaseError(
            f"Repository '{repo}' has no such release, or is private and {hint}. "
            f"Check {GITHUB_REPO_ENV}. For a private repository either run "
            f"'gh auth login' (the server reuses the CLI's token) or set "
            f"{GITHUB_TOKEN_ENVS[0]} to a token with 'contents: read'."
        )
    if status in (401, 403):
        remaining = exc.response.headers.get("x-ratelimit-remaining")
        if remaining == "0":
            return ReleaseError(
                "GitHub API rate limit exhausted. Set "
                f"{GITHUB_TOKEN_ENVS[0]} to raise the limit."
            )
        return ReleaseError(
            f"GitHub denied access to '{repo}' (HTTP {status}). "
            f"Set {GITHUB_TOKEN_ENVS[0]} to a token with 'contents: read'."
        )
    return ReleaseError(f"GitHub returned HTTP {status} for '{repo}'.")


def _parse_release(payload: dict[str, Any]) -> Release:
    assets = [
        Asset(
            name=item.get("name", ""),
            size_bytes=int(item.get("size", 0)),
            download_url=item.get("browser_download_url", ""),
            api_url=item.get("url", ""),
        )
        for item in payload.get("assets", [])
        if item.get("name") and item.get("browser_download_url")
    ]
    return Release(
        tag=payload.get("tag_name", ""),
        name=payload.get("name") or payload.get("tag_name", ""),
        published_at=payload.get("published_at"),
        prerelease=bool(payload.get("prerelease")),
        assets=assets,
    )


async def list_releases(*, limit: int = 30, repo: str | None = None) -> list[Release]:
    """List releases newest first, keeping only those that carry a checkpoint."""
    slug = repo or github_repo()
    url = f"{GITHUB_API}/repos/{slug}/releases"
    try:
        async with httpx.AsyncClient(
            timeout=_DOWNLOAD_TIMEOUT, follow_redirects=True
        ) as client:
            async def fetch_list():
                answer = await client.get(url, headers=_headers(),
                                          params={"per_page": limit})
                answer.raise_for_status()
                return answer

            response = await _with_retries(fetch_list, "listing releases")
            payload = response.json()
    except httpx.HTTPStatusError as exc:
        raise _explain_http_error(exc, slug) from exc
    except httpx.RequestError as exc:
        raise ReleaseError(f"Could not reach GitHub: {exc}") from exc

    releases = [_parse_release(item) for item in payload if isinstance(item, dict)]
    return [release for release in releases if release.model_assets]


async def get_release(tag: str, *, repo: str | None = None) -> Release:
    """Fetch one release by tag, or the newest when ``tag`` is 'latest'."""
    slug = repo or github_repo()
    suffix = "latest" if tag in ("", "latest") else f"tags/{tag}"
    url = f"{GITHUB_API}/repos/{slug}/releases/{suffix}"
    try:
        async with httpx.AsyncClient(
            timeout=_DOWNLOAD_TIMEOUT, follow_redirects=True
        ) as client:
            async def fetch_one():
                answer = await client.get(url, headers=_headers())
                answer.raise_for_status()
                return answer

            response = await _with_retries(fetch_one, "fetching the release")
            return _parse_release(response.json())
    except httpx.HTTPStatusError as exc:
        raise _explain_http_error(exc, slug) from exc
    except httpx.RequestError as exc:
        raise ReleaseError(f"Could not reach GitHub: {exc}") from exc


async def _fetch(client: httpx.AsyncClient, asset: Asset, destination: Path) -> None:
    """Stream one asset to disk, guarding against oversized responses."""
    if asset.size_bytes > MAX_ASSET_BYTES:
        raise ReleaseError(
            f"Asset '{asset.name}' is {asset.size_bytes} bytes, above the "
            f"{MAX_ASSET_BYTES} byte ceiling."
        )
    partial = destination.with_suffix(destination.suffix + ".part")
    written = 0
    try:
        # Prefer the API endpoint: it works for private and public releases
        # alike, while the browser URL only works when the repository is public.
        url = asset.api_url or asset.download_url
        headers = _headers()
        if asset.api_url:
            headers["Accept"] = "application/octet-stream"
        async with client.stream("GET", url, headers=headers) as response:
            response.raise_for_status()
            with partial.open("wb") as handle:
                async for chunk in response.aiter_bytes(chunk_size=1 << 20):
                    written += len(chunk)
                    if written > MAX_ASSET_BYTES:
                        raise ReleaseError(
                            f"Asset '{asset.name}' exceeded the size ceiling mid-download."
                        )
                    handle.write(chunk)
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def _parse_checksums(text: str) -> dict[str, str]:
    digests: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            digests[parts[-1].lstrip("*")] = parts[0].lower()
    return digests


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


async def download_model(
    *,
    model: str,
    tag: str = "latest",
    repo: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Download one checkpoint from a release into the local cache.

    Returns the cached paths plus whether a checksum was available and matched.
    A cached copy is reused unless ``force`` is set.
    """
    release = await get_release(tag, repo=repo)
    available = [asset.model_name for asset in release.model_assets]
    if not available:
        raise ReleaseError(f"Release '{release.tag}' carries no {MODEL_SUFFIX} asset.")

    wanted = model.removesuffix(MODEL_SUFFIX)
    model_asset = release.asset_named(f"{wanted}{MODEL_SUFFIX}")
    if model_asset is None:
        raise ReleaseError(
            f"Release '{release.tag}' has no checkpoint '{wanted}'. "
            f"It provides: {', '.join(available)}."
        )

    target_dir = cache_dir() / release.tag
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / model_asset.name
    checksum_asset = release.asset_named(CHECKSUM_ASSET)
    sums_path = target_dir / CHECKSUM_ASSET if checksum_asset is not None else None

    reused = model_path.is_file() and not force
    verified: bool | None = None

    missing_checksums = (
        checksum_asset is not None and sums_path is not None and not sums_path.is_file()
    )
    if not reused or missing_checksums:
        try:
            async with httpx.AsyncClient(
                timeout=_DOWNLOAD_TIMEOUT, follow_redirects=True
            ) as client:
                if not reused:
                    await _fetch(client, model_asset, model_path)
                if (
                    checksum_asset is not None
                    and sums_path is not None
                    and (not reused or missing_checksums)
                ):
                    await _fetch(client, checksum_asset, sums_path)
        except httpx.HTTPStatusError as exc:
            raise _explain_http_error(exc, repo or github_repo()) from exc
        except httpx.RequestError as exc:
            raise ReleaseError(f"Download failed: {exc}") from exc

    if sums_path is not None:
        digests = _parse_checksums(sums_path.read_text(encoding="utf-8"))
        expected = digests.get(model_asset.name)
        if expected is None:
            if not reused:
                model_path.unlink(missing_ok=True)
            raise ReleaseError(
                f"{CHECKSUM_ASSET} does not contain an entry for '{model_asset.name}'. "
                "The checkpoint was not accepted as verified."
            )
        actual = await asyncio.to_thread(_sha256, model_path)
        verified = actual == expected
        if not verified:
            model_path.unlink(missing_ok=True)
            raise ReleaseError(
                f"Checksum mismatch for '{model_asset.name}': the release "
                f"lists {expected}, the download hashed to {actual}. "
                "The file was discarded."
            )

    return {
        "model": wanted,
        "tag": release.tag,
        "model_path": str(model_path),
        "size_bytes": model_path.stat().st_size if model_path.is_file() else 0,
        "reused_cache": reused,
        "checksum_verified": verified,
    }


def cached_models() -> list[dict[str, Any]]:
    """Checkpoints already downloaded, newest tag directory first."""
    root = cache_dir()
    if not root.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for tag_dir in sorted(
        root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        if not tag_dir.is_dir():
            continue
        for model_path in sorted(tag_dir.glob(f"*{MODEL_SUFFIX}")):
            name = model_path.name[: -len(MODEL_SUFFIX)]
            found.append(
                {
                    "name": name,
                    "tag": tag_dir.name,
                    "path": str(model_path),
                    "size_bytes": model_path.stat().st_size,
                }
            )
    return found
