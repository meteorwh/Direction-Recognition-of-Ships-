"""JSON/CSV I/O for geometry results.

NumPy scalars, arrays, dataclasses and enums are converted explicitly so that
every intermediate artefact is plain, diff-able JSON and can be re-read by the
evaluation stage without any pickle.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def to_jsonable(obj: Any) -> Any:
    """Recursively convert *obj* into JSON-serialisable Python builtins."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return obj


def write_json(path: str | Path, obj: Any, *, indent: int | None = 2) -> Path:
    """Write *obj* as UTF-8 JSON, creating parent directories as needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = to_jsonable(obj)
    text = json.dumps(payload, indent=indent, ensure_ascii=False, allow_nan=False)
    out.write_text(text, encoding="utf-8")
    return out


def read_json(path: str | Path) -> Any:
    """Read a JSON file written by :func:`write_json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Write rows to CSV; column order is given or taken from the first row."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    materialised = [to_jsonable(dict(row)) for row in rows]
    if fieldnames is None:
        ordered: list[str] = []
        for row in materialised:
            for key in row:
                if key not in ordered:
                    ordered.append(key)
        fieldnames = ordered
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        for row in materialised:
            writer.writerow({key: _csv_cell(row.get(key, "")) for key in fieldnames})
    return out


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return value


def read_csv(path: str | Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of dictionaries."""
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
