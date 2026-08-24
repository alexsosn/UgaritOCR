#!/usr/bin/env python3
"""Read whole books on a Kaggle GPU, and bring the results back.

A book of a thousand pages takes hours on a laptop and the machine is unusable
meanwhile. Kaggle gives a free GPU session, which turns the same job into
something that runs unattended while the laptop is free.

Three steps, each of which can be run alone:

    upload    put the PDFs in a private Kaggle dataset
    launch    push the notebook and start it
    collect   download the finished PDFs and text

The books stay private: the dataset is created private and nothing about it is
published. The notebook clones this repository on the Kaggle side and fetches
the checkpoint from its releases, so nothing but the PDFs is uploaded.

    uv run python scripts/kaggle_recognise.py upload BOOK.pdf ANOTHER.pdf
    uv run python scripts/kaggle_recognise.py launch
    uv run python scripts/kaggle_recognise.py collect --into out/

Requires the Kaggle CLI to be authenticated: `kaggle` reads ~/.kaggle/kaggle.json.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = PROJECT_ROOT / "kaggle" / "recognise_books.ipynb"
DATASET_SLUG = "ugaritocr-books"
KERNEL_SLUG = "ugaritocr-recognise-books"


def kaggle_command() -> list[str]:
    """However the Kaggle CLI is available here.

    Installed on PATH for some, run through uvx for others; asking the caller
    to install it a particular way is a needless obstacle when both work.
    """
    if shutil.which("kaggle"):
        return ["kaggle"]
    if shutil.which("uvx"):
        return ["uvx", "kaggle"]
    raise RuntimeError("The Kaggle CLI is not available: install `kaggle`, or `uv`.")


def kaggle(*arguments: str, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run([*kaggle_command(), *arguments],
                            capture_output=True, text=True)
    if check and result.returncode != 0:
        # Strip the progress bar: kaggle writes tqdm to the same stream as its
        # errors, so an unfiltered message can be a bar and nothing else.
        detail = [line.strip() for line
                  in (result.stdout + result.stderr).replace("\r", "\n").split("\n")
                  if line.strip() and "%|" not in line and "B/s" not in line]
        raise RuntimeError(f"kaggle {' '.join(arguments)} failed: "
                           + " | ".join(detail[-3:] or ["no message"]))
    return result


def whoami() -> str:
    """The account the CLI is signed in as.

    Asked of the CLI rather than read from a file, because the file depends on
    how the account was authenticated: an API token lands in kaggle.json, while
    signing in through the browser writes credentials.json instead, and only
    the CLI knows which is in force.
    """
    shown = kaggle("config", "view", check=False)
    for line in (shown.stdout + shown.stderr).splitlines():
        if "username:" in line:
            name = line.split("username:", 1)[1].strip()
            if name and name.lower() != "none":
                return name
    token = Path.home() / ".kaggle" / "kaggle.json"
    if token.is_file():
        return json.loads(token.read_text(encoding="utf-8"))["username"]
    raise RuntimeError("Not signed in to Kaggle: run `kaggle auth login`.")


def upload(books: list[Path], owner: str) -> str:
    handle = f"{owner}/{DATASET_SLUG}"
    with tempfile.TemporaryDirectory() as temporary:
        staging = Path(temporary)
        for book in books:
            if not book.is_file():
                raise FileNotFoundError(book)
            shutil.copy2(book, staging / book.name)
        (staging / "dataset-metadata.json").write_text(json.dumps({
            "title": "UgaritOCR books to read",
            "id": handle,
            "licenses": [{"name": "other"}],
        }, indent=2), encoding="utf-8")
        size = sum(b.stat().st_size for b in books) / 1e6
        print(f"Uploading {len(books)} book(s), {size:.0f} MB, to {handle}")
        # A dataset that does not exist yet must be created; `version` uploads
        # the files and only then fails, with a message that does not always
        # say why, so any failure earns one create attempt.
        added = kaggle("datasets", "version", "-p", str(staging),
                       "-m", f"{len(books)} book(s)", "--dir-mode", "zip", check=False)
        if added.returncode != 0:
            kaggle("datasets", "create", "-p", str(staging), "--dir-mode", "zip")
    print(f"  {handle} ready")
    return handle


def launch(owner: str, probe_only: bool = False, benchmark_pages: int = 0) -> str:
    handle = f"{owner}/{KERNEL_SLUG}"
    with tempfile.TemporaryDirectory() as temporary:
        staging = Path(temporary)
        pushed = staging / NOTEBOOK.name
        shutil.copy2(NOTEBOOK, pushed)
        if probe_only:
            # Kaggle publishes a kernel's log only once its version ends, so a
            # question about the first minute of a twelve-hour run cannot be
            # answered until the run is over. This ends it after the check.
            pushed.write_text(
                pushed.read_text(encoding="utf-8").replace(
                    "PROBE_ONLY = False", "PROBE_ONLY = True"),
                encoding="utf-8")
            print("Probe only: the run stops after the device check.")
        if benchmark_pages:
            pushed.write_text(
                pushed.read_text(encoding="utf-8").replace(
                    "BENCHMARK_PAGES = 0",
                    f"BENCHMARK_PAGES = {benchmark_pages}"),
                encoding="utf-8")
            print(f"Benchmark: the run stops after {benchmark_pages} pages.")
        (staging / "kernel-metadata.json").write_text(json.dumps({
            "id": handle,
            "title": "UgaritOCR recognise books",
            "code_file": NOTEBOOK.name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": "true",
            "enable_gpu": "true",
            "enable_internet": "true",
            "dataset_sources": [f"{owner}/{DATASET_SLUG}"],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }, indent=2), encoding="utf-8")
        kaggle("kernels", "push", "-p", str(staging))
    print(f"Started {handle}\n  https://www.kaggle.com/code/{handle}")
    return handle


def status(owner: str) -> str:
    result = kaggle("kernels", "status", f"{owner}/{KERNEL_SLUG}", check=False)
    text = (result.stdout + result.stderr).strip()
    for state in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
        if state in text:
            return state
    return text.splitlines()[-1] if text else "unknown"


def collect(owner: str, into: Path) -> int:
    into.mkdir(parents=True, exist_ok=True)
    state = status(owner)
    if state not in ("COMPLETE", "ERROR"):
        # Kaggle publishes a kernel's output only once its version finishes, so
        # there is nothing to fetch before then.
        print(f"Still {state}; output is published only when the run ends.")
        return 1
    kaggle("kernels", "output", f"{owner}/{KERNEL_SLUG}", "-p", str(into))
    produced = sorted(p for p in into.rglob("*") if p.is_file())
    for path in produced:
        print(f"  {path.relative_to(into)}  {path.stat().st_size/1e6:.1f} MB")
    return 0 if produced else 1


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    up = sub.add_parser("upload", help="Put the PDFs in a private dataset.")
    up.add_argument("books", nargs="+", type=Path)
    go = sub.add_parser("launch", help="Push the notebook and start it.")
    go.add_argument("--probe-only", action="store_true",
                    help="Stop after checking which device works, so the log "
                         "is published in minutes rather than hours.")
    go.add_argument("--benchmark-pages", type=int, default=0, metavar="N",
                    help="Stop after timing one end-to-end chunk of N pages.")
    sub.add_parser("status", help="Report the run's state.")
    down = sub.add_parser("collect", help="Download the finished output.")
    down.add_argument("--into", type=Path, default=Path("kaggle-output"))
    down.add_argument("--wait", action="store_true",
                      help="Poll until the run ends, then download.")
    arguments = parser.parse_args()

    owner = whoami()
    if arguments.step == "upload":
        upload(arguments.books, owner)
    elif arguments.step == "launch":
        if arguments.probe_only and arguments.benchmark_pages:
            go.error("--probe-only and --benchmark-pages are mutually exclusive")
        if arguments.benchmark_pages < 0:
            go.error("--benchmark-pages must be positive")
        launch(owner, probe_only=arguments.probe_only,
               benchmark_pages=arguments.benchmark_pages)
    elif arguments.step == "status":
        print(status(owner))
    elif arguments.step == "collect":
        while arguments.wait and status(owner) in ("RUNNING", "QUEUED"):
            time.sleep(300)
        return collect(owner, arguments.into)
    return 0


if __name__ == "__main__":
    sys.exit(main())
