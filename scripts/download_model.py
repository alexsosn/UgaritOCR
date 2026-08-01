#!/usr/bin/env python3
"""Fetch a recognition checkpoint from a GitHub release.

Checkpoints are release assets rather than repository files: they are tens of
megabytes and change independently of the code. This is the command-line way in,
using the same downloader the MCP server calls, so the two cannot disagree about
what a release contains or when a download counts as verified.

When the release attaches a ``SHA256SUMS`` asset the file is hashed against it
and discarded on mismatch, so a truncated or substituted download fails loudly
instead of being handed to the recogniser.

    uv run python scripts/download_model.py --list
    uv run python scripts/download_model.py --into models/
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import shutil
import sys
from pathlib import Path

# httpx logs every request at INFO, and a release asset URL carries a signed
# token in its query string. Printing that to the terminal puts a live
# credential into scrollback and any log file the output is piped to.
logging.getLogger("httpx").setLevel(logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mcp_server.releases import (  # noqa: E402
    ReleaseError,
    download_model,
    list_releases,
)


async def show_releases(repo: str | None, limit: int) -> int:
    releases = await list_releases(limit=limit, repo=repo)
    if not releases:
        print("No releases carry a checkpoint yet.")
        return 1
    for release in releases:
        models = [asset.model_name for asset in release.assets if asset.is_model]
        checksums = "verified" if release.asset_named("SHA256SUMS") else "unverified"
        print(f"{release.tag:20} {', '.join(models) or '(no checkpoint)':40} {checksums}")
    return 0


async def fetch(repo: str | None, tag: str | None, model: str | None,
                into: Path | None, force: bool) -> int:
    if model is None:
        # The library needs a name; work it out from the release rather than
        # making every caller look one up. Passing tag=None would ask GitHub for
        # a release literally called "None".
        releases = await list_releases(limit=20, repo=repo)
        candidates = [
            release for release in releases
            if (tag is None or release.tag == tag)
            and any(asset.is_model for asset in release.assets)
        ]
        if not candidates:
            raise ReleaseError("No release carries a checkpoint.")
        chosen = candidates[0]
        tag = tag or chosen.tag
        names = [asset.model_name for asset in chosen.assets if asset.is_model]
        if len(names) > 1:
            raise ReleaseError(
                f"Release {chosen.tag} carries {len(names)} checkpoints "
                f"({', '.join(names)}); pick one with --model."
            )
        model = names[0]

    arguments = {"model": model, "force": force, "repo": repo}
    if tag:
        arguments["tag"] = tag
    result = await download_model(**arguments)
    source = Path(result["model_path"])
    verified = result["checksum_verified"]
    state = {True: "checksum verified", False: "checksum FAILED", None: "no checksums published"}
    print(f"{result['model']} from release {result['tag']} "
          f"({result['size_bytes'] / 1024**2:.1f} MB, {state[verified]})")
    print(f"  cached at {source}")
    if into is not None:
        into.mkdir(parents=True, exist_ok=True)
        target = into / source.name
        shutil.copy2(source, target)
        print(f"  copied to {target}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="Show releases and exit.")
    parser.add_argument("--tag", help="Release tag. Defaults to the latest.")
    parser.add_argument("--model", help="Checkpoint name. Defaults to the only one.")
    parser.add_argument("--repo", help="owner/name. Defaults to the configured repository.")
    parser.add_argument("--into", type=Path, default=Path("models"),
                        help="Copy the checkpoint here as well as into the cache.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached.")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    try:
        if args.list:
            return asyncio.run(show_releases(args.repo, args.limit))
        return asyncio.run(fetch(args.repo, args.tag, args.model, args.into, args.force))
    except ReleaseError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
