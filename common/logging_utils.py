"""Failure accounting shared by every stage.

The evaluation protocol of the paper is absolute: the denominator is always
the 1,228 annotated test instances, so a failure must never remove a sample.
Every stage therefore records *why* it could not produce a result into a
:class:`FailureReport`, which is flushed to ``failure_report.json`` at the end
of a run.  Counts per reason are also printed, so a silent regression becomes
visible immediately.
"""

from __future__ import annotations

import csv
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable


class FailureReason(str, Enum):
    """Every distinguishable failure mode of the pipeline."""

    # ---- data preparation -------------------------------------------------
    IMAGE_MISSING = "image_missing"
    IMAGE_UNREADABLE = "image_unreadable"
    XML_MISSING = "xml_missing"
    XML_PARSE_ERROR = "xml_parse_error"
    OBJECTS_EMPTY = "objects_empty"
    SPLIT_MISMATCH = "split_mismatch"
    DEGENERATE_HBB = "degenerate_hbb"
    BBOX_EMPTY_AFTER_CLIP = "bbox_empty_after_clip"

    # ---- ground-truth bow labelling (kept, flagged, never dropped) --------
    HEADER_MISSING = "header_missing"
    HEADER_NONFINITE = "header_nonfinite"
    HEADER_NEAR_CENTER = "header_near_center"
    HEADER_OFF_AXIS = "header_off_axis"
    DEGENERATE_ROTATED_BOX = "degenerate_rotated_box"

    # ---- stage 1: detection ----------------------------------------------
    DETECTOR_LOAD_ERROR = "detector_load_error"
    DETECTION_RUN_ERROR = "detection_run_error"
    NO_DETECTION = "no_detection"

    # ---- stage 2: segmentation -------------------------------------------
    ROI_TOO_SMALL = "roi_too_small"
    KMEANS_ERROR = "kmeans_error"
    EMPTY_MASK = "empty_mask"
    MASK_TOO_SMALL = "mask_too_small"
    MASK_SUSPECT = "mask_suspect"

    # ---- stage 2.5: contour ----------------------------------------------
    CONTOUR_EMPTY = "contour_empty"
    CONTOUR_TOO_SHORT = "contour_too_short"
    CONTOUR_ERROR = "contour_error"
    SMOOTH_ERROR = "smooth_error"
    RESAMPLE_ERROR = "resample_error"

    # ---- stage 3: PCA / endpoints / kappa --------------------------------
    PCA_DEGENERATE = "pca_degenerate"
    PCA_ERROR = "pca_error"
    ENDPOINT_DEGENERATE = "endpoint_degenerate"
    KAPPA_ILL_CONDITIONED = "kappa_ill_conditioned"
    KAPPA_UNDEFINED = "kappa_undefined"
    KAPPA_TIE = "kappa_tie"
    FALLBACK_USED = "fallback_used"

    # ---- evaluation -------------------------------------------------------
    DETECTION_MISMATCH = "detection_mismatch"
    PREDICTION_MISSING = "prediction_missing"
    GEOMETRY_ERROR = "geometry_error"


@dataclass
class FailureRecord:
    """One classified failure."""

    stage: str
    reason: str
    image_id: str | None = None
    instance_id: str | None = None
    detail: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_flat(self) -> dict[str, Any]:
        """Flatten to a CSV-friendly row."""
        row = {
            "stage": self.stage,
            "reason": self.reason,
            "image_id": self.image_id or "",
            "instance_id": self.instance_id or "",
            "detail": self.detail or "",
        }
        for key, value in self.extra.items():
            row[f"extra_{key}"] = value
        return row


class FailureReport:
    """Accumulates failures and writes ``failure_report.json`` / ``.csv``."""

    def __init__(self, path: str | Path, *, console: bool = False) -> None:
        self.path = Path(path)
        self.console = console
        self.records: list[FailureRecord] = []
        self._counts: dict[str, int] = {}

    # ------------------------------------------------------------------ record
    def add(
        self,
        stage: str,
        reason: str | FailureReason,
        *,
        image_id: str | None = None,
        instance_id: str | None = None,
        detail: str | None = None,
        **extra: Any,
    ) -> None:
        """Record one failure.

        ``reason`` accepts a :class:`FailureReason` or any free-form string used
        for stage-specific detail; the first path segment is always counted.
        """
        reason_value = reason.value if isinstance(reason, FailureReason) else str(reason)
        record = FailureRecord(
            stage=stage,
            reason=reason_value,
            image_id=image_id,
            instance_id=instance_id,
            detail=detail,
            extra=dict(extra),
        )
        self.records.append(record)
        key = f"{stage}/{reason_value}"
        self._counts[key] = self._counts.get(key, 0) + 1
        if self.console:
            logging.getLogger("failure").warning(
                "%s %s image=%s instance=%s :: %s",
                stage,
                reason_value,
                image_id,
                instance_id,
                detail or "",
            )

    # ------------------------------------------------------------------ query
    @property
    def counts(self) -> dict[str, int]:
        """Number of failures per ``stage/reason`` key."""
        return dict(self._counts)

    def count_of(self, reason: str | FailureReason) -> int:
        """Total number of records for one reason, across stages."""
        value = reason.value if isinstance(reason, FailureReason) else reason
        return sum(count for key, count in self._counts.items() if key.endswith(f"/{value}"))

    def __len__(self) -> int:
        return len(self.records)

    # ------------------------------------------------------------------ output
    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable summary of the whole report."""
        return {
            "n_failures": len(self.records),
            "counts": dict(sorted(self._counts.items())),
            "by_stage": _group(self.records, "stage"),
            "by_reason": _group(self.records, "reason"),
            "records": [asdict(r) for r in self.records],
        }

    def save(self) -> Path:
        """Write JSON (full detail) and CSV (flat) next to the results."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )
        csv_path = self.path.with_suffix(".csv")
        rows = [r.as_flat() for r in self.records]
        fieldnames = ["stage", "reason", "image_id", "instance_id", "detail"]
        extra_keys = sorted({k for row in rows for k in row if k.startswith("extra_")})
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames + extra_keys)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: row.get(k, "") for k in fieldnames + extra_keys})
        return self.path

    def summary_line(self) -> str:
        """One-line summary suitable for the log and for the README."""
        if not self._counts:
            return "no failures recorded"
        parts = [f"{key}={value}" for key, value in sorted(self._counts.items())]
        return f"{len(self.records)} failures: " + ", ".join(parts)


def _group(records: Iterable[FailureRecord], attr: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        key = getattr(record, attr)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def setup_logger(
    name: str,
    log_file: str | Path | None = None,
    level: str | int = "INFO",
) -> logging.Logger:
    """Create a console (+ optional file) logger without duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream = logging.StreamHandler(stream=sys.stdout)
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger
