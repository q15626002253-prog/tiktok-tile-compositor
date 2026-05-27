from __future__ import annotations

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"
CACHE_DIR = ROOT_DIR / ".cache"


def to_abs(path_or_url: str) -> Path | None:
    if not path_or_url:
        return None

    value = path_or_url.strip()
    if value.startswith(("http://", "https://", "file://")):
        return None

    path = Path(value)
    if path.is_absolute():
        return path
    return ROOT_DIR / path


def to_project_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return str(path.resolve())

