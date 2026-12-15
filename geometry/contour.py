"""Mask cleanup, outer-contour extraction, periodic smoothing and resampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from common.config import Config
from common.errors import GeometryError
from common.logging_utils import FailureReason

# ITU-R BT.601 luma weights: the definition of "grayscale", not a tuned value.
_LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float64)


@dataclass
class ContourResult:
    """Everything the orientation stage and the figures need from a mask."""

    cleaned_mask: np.ndarray          # bool[H, W]
    raw_contour: np.ndarray           # float[N, 2] in (x, y) pixel coordinates
    smoothed_contour: np.ndarray      # float[M, 2]
    resampled_contour: np.ndarray     # float[K, 2], uniform arc length
    spacing_px: float                 # nominal step P/n (or arc_step_px) used for Eq. 12
    perimeter_px: float               # smoothed perimeter P (Eq. 11)
    area_px: float


def _cv2():
    """Import OpenCV lazily.

    The pure-math helpers of this module (Gaussian smoothing, resampling) are
    unit-tested on machines without OpenCV, so the import stays inside the two
    functions that actually need it.
    """
    import cv2

    return cv2


def to_gray(image: np.ndarray) -> np.ndarray:
    """Return a float grayscale image in ``[0, 255]``.

    Accepts ``H x W`` or ``H x W x C`` arrays; multi-channel input is converted
    with the BT.601 luma weights.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        return array.astype(np.float64)
    if array.ndim != 3:
        raise ValueError(f"expected a 2-D or 3-D image, got shape {array.shape}")
    channels = array.shape[2]
    if channels == 1:
        return array[..., 0].astype(np.float64)
    if channels >= 3:
        return array[..., :3].astype(np.float64) @ _LUMA
    return array.mean(axis=2).astype(np.float64)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed background regions of a binary mask."""
    cv2 = _cv2()
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if binary.size == 0:
        return binary.astype(bool)
    height, width = binary.shape
    padded = np.pad(binary, 1, mode="constant", constant_values=0)
    flood = padded.copy()
    cv2.floodFill(flood, np.zeros((height + 4, width + 4), np.uint8), (0, 0), 1)
    holes = flood[1:-1, 1:-1] == 0
    return (padded[1:-1, 1:-1] > 0) | holes


def clean_mask(mask: np.ndarray, cfg: Config) -> np.ndarray:
    """Open/close the mask, then fill holes.

    The 3x3 kernel of the paper is used first.  If it erases the mask entirely
    (grayscale hulls thinner than the kernel), the configured fallback kernel is
    tried once so that a thin ship is not silently lost.
    """
    cv2 = _cv2()
    binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
    morphology = cfg.section("contour.morphology")
    open_k = int(morphology["open_kernel"])
    close_k = int(morphology["close_kernel"])

    def apply(kernel_size: int) -> np.ndarray:
        out = binary.copy()
        if open_k > 0:
            out = cv2.morphologyEx(
                out, cv2.MORPH_OPEN, np.ones((kernel_size, kernel_size), np.uint8),
                iterations=int(morphology["open_iterations"]),
            )
        if close_k > 0:
            out = cv2.morphologyEx(
                out, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8),
                iterations=int(morphology["close_iterations"]),
            )
        return out

    cleaned = apply(open_k)
    if not cleaned.any() and int(morphology["fallback_kernel"]) != open_k:
        cleaned = apply(int(morphology["fallback_kernel"]))
    if bool(morphology["fill_holes"]):
        cleaned = fill_holes(cleaned)
    return cleaned > 0


def extract_outer_contour(mask: np.ndarray) -> np.ndarray:
    """Largest external contour with ``RETR_EXTERNAL, CHAIN_APPROX_NONE``."""
    cv2 = _cv2()
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise GeometryError(FailureReason.CONTOUR_EMPTY, "no external contour")
    contour = max(contours, key=cv2.contourArea)
    points = contour.reshape(-1, 2).astype(np.float64)
    if len(points) < 3:
        raise GeometryError(FailureReason.CONTOUR_TOO_SHORT, f"{len(points)} points")
    return points


def polygon_area(points: np.ndarray) -> float:
    """Absolute area of a closed polygon (shoelace formula)."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def closed_perimeter(points: np.ndarray) -> float:
    """Perimeter of a closed polyline."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return 0.0
    deltas = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    return float(np.linalg.norm(deltas, axis=1).sum())


def mean_spacing(points: np.ndarray) -> float:
    """Average distance between consecutive points of a closed contour."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        return 1.0
    deltas = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    return float(np.linalg.norm(deltas, axis=1).mean())


def gaussian_kernel_1d(sigma: float, truncate: float = 4.0) -> np.ndarray:
    """Normalised 1-D Gaussian kernel of half-width ``truncate * sigma``."""
    if sigma <= 0:
        return np.ones(1, dtype=np.float64)
    radius = max(1, int(round(truncate * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    return kernel / kernel.sum()


def smooth_closed_contour(
    points: np.ndarray,
    sigma_px: float,
    periodic: bool = True,
) -> np.ndarray:
    """Gaussian-smooth contour coordinates.

    ``sigma_px`` is expressed in pixels; it is converted to a number of contour
    samples through the mean point spacing so that the same physical smoothing
    is applied to contours of different digitisation density.
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        raise GeometryError(FailureReason.CONTOUR_TOO_SHORT, f"{len(pts)} points")
    if sigma_px <= 0:
        return pts.copy()

    spacing = max(mean_spacing(pts), 1e-6)
    sigma_index = max(sigma_px / spacing, 1e-6)
    kernel = gaussian_kernel_1d(sigma_index)
    pad = len(kernel) // 2

    if periodic:
        padded = np.concatenate([pts[-pad:], pts, pts[:pad]], axis=0) if pad else pts
    else:
        padded = np.pad(pts, ((pad, pad), (0, 0)), mode="edge")

    smoothed = np.empty_like(pts)
    for dim in range(pts.shape[1]):
        smoothed[:, dim] = np.convolve(padded[:, dim], kernel, mode="valid")
    return smoothed


def resample_closed_contour(
    points: np.ndarray,
    mode: str,
    n_points: int,
    arc_step_px: float,
) -> np.ndarray:
    """Resample a closed contour at uniform arc length.

    ``mode == "n_points"`` returns exactly *n_points* samples starting at the
    first input point; ``mode == "arc_step"`` walks the contour every
    *arc_step_px* pixels.  Both keep the contour closed (no duplicated point).
    """
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        raise GeometryError(FailureReason.CONTOUR_TOO_SHORT, f"{len(pts)} points")

    closed = np.vstack([pts, pts[:1]])
    segment_lengths = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(segment_lengths)])
    total = float(cumulative[-1])
    if total <= 0:
        raise GeometryError(FailureReason.RESAMPLE_ERROR, "zero perimeter")

    if mode == "n_points":
        count = int(n_points)
        step = total / count
    elif mode == "arc_step":
        step = float(arc_step_px)
        count = max(3, int(round(total / step)))
    else:
        raise ValueError(f"contour.resample.mode must be n_points|arc_step, got {mode!r}")
    if count < 3:
        raise GeometryError(FailureReason.RESAMPLE_ERROR, f"only {count} samples")

    targets = np.arange(count, dtype=np.float64) * step
    targets = np.clip(targets, 0.0, np.nextafter(total, 0.0))
    xs = np.interp(targets, cumulative, closed[:, 0])
    ys = np.interp(targets, cumulative, closed[:, 1])
    return np.stack([xs, ys], axis=1)


def process_mask(mask: np.ndarray, cfg: Config) -> ContourResult:
    """Full contour pipeline: clean -> extract -> smooth -> resample."""
    cleaned = clean_mask(mask, cfg)
    if not cleaned.any():
        raise GeometryError(FailureReason.EMPTY_MASK, "mask empty after morphology")

    raw = extract_outer_contour(cleaned)
    if len(raw) < int(cfg["contour.min_contour_points"]):
        raise GeometryError(FailureReason.CONTOUR_TOO_SHORT, f"{len(raw)} raw points")

    try:
        smoothed = smooth_closed_contour(
            raw, float(cfg["contour.smooth.sigma_px"]), bool(cfg["contour.smooth.periodic"])
        )
    except GeometryError:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise GeometryError(FailureReason.SMOOTH_ERROR, str(exc)) from exc

    resample = cfg.section("contour.resample")
    try:
        resampled = resample_closed_contour(
            smoothed,
            str(resample["mode"]),
            int(resample["n_points"]),
            float(resample["arc_step_px"]),
        )
    except GeometryError:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise GeometryError(FailureReason.RESAMPLE_ERROR, str(exc)) from exc

    if len(resampled) < int(cfg["contour.min_contour_points"]):
        raise GeometryError(FailureReason.RESAMPLE_ERROR, f"{len(resampled)} samples")

    # The manuscript's s and its sample offset use the smoothed perimeter P and
    # the nominal step P/200 (Eq. 11-12), not the chord polygon of the samples.
    smoothed_perimeter = closed_perimeter(smoothed)
    if str(resample["mode"]) == "n_points":
        spacing = smoothed_perimeter / len(resampled)
    else:
        spacing = float(resample["arc_step_px"])
    return ContourResult(
        cleaned_mask=cleaned,
        raw_contour=raw,
        smoothed_contour=smoothed,
        resampled_contour=resampled,
        spacing_px=float(spacing),
        perimeter_px=float(smoothed_perimeter),
        area_px=polygon_area(resampled),
    )


def save_contours_npz(path: str | Path, result: ContourResult) -> Path:
    """Persist raw *and* smoothed contours for the paper figures / debugging."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        raw_contour=result.raw_contour,
        smoothed_contour=result.smoothed_contour,
        resampled_contour=result.resampled_contour,
        spacing_px=np.array(result.spacing_px),
        perimeter_px=np.array(result.perimeter_px),
        area_px=np.array(result.area_px),
    )
    return out


def contour_summary(result: ContourResult) -> dict[str, Any]:
    """Compact, JSON-serialisable description used in logs."""
    return {
        "n_raw": int(len(result.raw_contour)),
        "n_resampled": int(len(result.resampled_contour)),
        "spacing_px": round(result.spacing_px, 3),
        "perimeter_px": round(result.perimeter_px, 2),
        "area_px": round(result.area_px, 2),
    }
