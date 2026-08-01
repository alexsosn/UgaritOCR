"""Discovery of the recognition checkpoints available on this machine."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import DEFAULT_MODEL_ENV, MODELS_DIR

#: Fine-tuned checkpoints are named ugaritic_*. Anything else in models/ is a
#: transfer-learning base. Names come from different runs, so a trailing number
#: means something only within one series and never orders checkpoints across
#: them -- modification time does.
_UGARITIC_PREFIX = "ugaritic_"
_TRAILING_NUMBER_RE = re.compile(r"(\d+)$")


@dataclass
class ModelEntry:
    """A recognition checkpoint on disk."""

    name: str
    path: Path
    size_bytes: int
    #: mtime, used to order checkpoints whose names come from different series.
    modified_at: float = 0.0
    checkpoint_number: int | None = None
    is_base_model: bool = False
    #: "local" for a checkpoint in models/, "release" for one downloaded from GitHub.
    source: str = "local"
    #: Release tag the checkpoint came from, when downloaded.
    tag: str | None = None

    @property
    def evaluated(self) -> bool:
        return False

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "checkpoint_number": self.checkpoint_number,
            "is_base_model": self.is_base_model,
            "evaluated": self.evaluated,
            "source": self.source,
            "tag": self.tag,
        }


def _make_entry(
    name: str,
    path: Path,
    *,
    source: str,
    tag: str | None = None,
) -> ModelEntry:
    stat = path.stat()
    is_base = not name.startswith(_UGARITIC_PREFIX)
    match = None if is_base else _TRAILING_NUMBER_RE.search(name)
    return ModelEntry(
        name=name,
        path=path,
        size_bytes=stat.st_size,
        modified_at=stat.st_mtime,
        checkpoint_number=int(match.group(1)) if match else None,
        is_base_model=is_base,
        source=source,
        tag=tag,
    )


def list_models() -> list[ModelEntry]:
    """Checkpoints usable right now: local ones plus anything downloaded.

    A checkpoint downloaded from a release wins over a same-named local file,
    because a downloaded artefact is the one that was published deliberately.
    """
    from .releases import cached_models  # local import: avoids a cycle


    by_name: dict[str, ModelEntry] = {}

    if MODELS_DIR.is_dir():
        for path in sorted(MODELS_DIR.glob("*.mlmodel")):
            by_name[path.stem] = _make_entry(
                path.stem, path, source="local"
            )

    for record in cached_models():
        path = Path(record["path"])
        if not path.is_file():
            continue
        by_name[record["name"]] = _make_entry(
            record["name"], path, source="release", tag=record.get("tag")
        )

    entries = list(by_name.values())
    entries.sort(
        key=lambda entry: (not entry.is_base_model, entry.modified_at), reverse=True
    )
    return entries


def default_model() -> ModelEntry:
    """Pick the checkpoint to use when the caller does not name one.

    The newest fine-tuned checkpoint wins, overridable with
    ``UGARITIC_OCR_DEFAULT_MODEL``. Evaluation status deliberately does not
    influence the choice: a freshly trained checkpoint usually has no local
    report yet, and preferring evaluated ones silently pins the server to an
    older model.
    """
    entries = list_models()
    if not entries:
        raise FileNotFoundError(
            f"No .mlmodel checkpoints found in {MODELS_DIR}. "
            "Train a model first, or point the server at a populated models/ directory."
        )

    override = os.environ.get(DEFAULT_MODEL_ENV, "").strip()
    if override:
        wanted = Path(override).stem
        for entry in entries:
            if entry.name == wanted:
                return entry
        available = ", ".join(entry.name for entry in entries[:10])
        raise FileNotFoundError(
            f"{DEFAULT_MODEL_ENV} names '{override}' but no such checkpoint exists. "
            f"Available: {available}"
        )

    trained = [entry for entry in entries if not entry.is_base_model]
    return (trained or entries)[0]


def resolve_model(name: str | None) -> ModelEntry:
    """Resolve a caller-supplied checkpoint name, or fall back to the default."""
    if not name:
        return default_model()

    wanted = Path(name).stem
    entries = list_models()
    for entry in entries:
        if entry.name == wanted:
            return entry
    available = ", ".join(entry.name for entry in entries[:10])
    raise FileNotFoundError(
        f"Unknown model '{name}'. Available checkpoints include: {available}. "
        "Call ugaritic_list_models for the full inventory."
    )
