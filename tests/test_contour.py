"""Unit tests for the pure-numpy parts of ``geometry/contour.py``.

The OpenCV-dependent helpers (morphology, contour extraction) are covered by
tests that skip when ``cv2`` is not installed, so the smoothing/resampling
mathematics is testable everywhere.
"""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

from common.config import load_config
from common.errors import GeometryError
from geometry.contour import (
    closed_perimeter,
    extract_outer_contour,
    mean_spacing,
    process_mask,
    polygon_area,
    resample_closed_contour,
    smooth_closed_contour,
)

HAS_CV2 = importlib.util.find_spec("cv2") is not None
needs_cv2 = pytest.mark.skipif(not HAS_CV2, reason="OpenCV is not installed")


def noisy_circle(radius: float = 50.0, n: int = 100, noise: float = 2.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    radii = radius + rng.normal(0.0, noise, size=n)
    return np.column_stack(
        [100.0 + radii * np.cos(angles), 100.0 + radii * np.sin(angles)]
    )


def arc_positions(contour: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Arc-length coordinate of each sample projected on the source polyline."""
    closed = np.vstack([contour, contour[:1]])
    segments = closed[1:] - closed[:-1]
    lengths = np.linalg.norm(segments, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
    positions = []
    for point in samples:
        offset = point - closed[:-1]
        t = np.clip((offset * segments).sum(axis=1) / np.maximum(lengths**2, 1e-12), 0.0, 1.0)
        projections = closed[:-1] + t[:, None] * segments
        distance = np.linalg.norm(projections - point, axis=1)
        index = int(np.argmin(distance))
        positions.append(cumulative[index] + t[index] * lengths[index])
    return np.asarray(positions)


def test_resample_returns_requested_count_and_uniform_arc_length() -> None:
    points = noisy_circle()
    resampled = resample_closed_contour(points, "n_points", 200, 1.0)
    assert resampled.shape == (200, 2)

    positions = arc_positions(points, resampled)
    gaps = np.diff(np.append(positions, positions[0] + closed_perimeter(points)))
    # uniform *arc length*: consecutive samples are one step apart along the
    # source polyline, even though their Euclidean distances differ at corners
    assert gaps.std() < 1e-6
    assert gaps.mean() == pytest.approx(closed_perimeter(points) / 200, rel=1e-6)


def test_resample_arc_step_keeps_perimeter() -> None:
    points = noisy_circle()
    resampled = resample_closed_contour(points, "arc_step", 200, 2.0)
    assert len(resampled) == pytest.approx(closed_perimeter(points) / 2.0, rel=0.05)
    assert closed_perimeter(resampled) == pytest.approx(closed_perimeter(points), rel=0.05)


def test_resample_rejects_bad_mode_and_short_input() -> None:
    points = noisy_circle()
    with pytest.raises(ValueError):
        resample_closed_contour(points, "banana", 200, 1.0)
    with pytest.raises(GeometryError):
        resample_closed_contour(np.zeros((2, 2)), "n_points", 10, 1.0)


def test_smoothing_reduces_digitisation_roughness() -> None:
    points = noisy_circle(noise=2.0)
    smoothed = smooth_closed_contour(points, sigma_px=2.0, periodic=True)

    def roughness(contour: np.ndarray) -> float:
        second = contour - 0.5 * (np.roll(contour, 1, axis=0) + np.roll(contour, -1, axis=0))
        return float(np.mean(np.sum(second**2, axis=1)))

    assert roughness(smoothed) < 0.5 * roughness(points)
    assert len(smoothed) == len(points)
    # closing the curve explicitly keeps the geometry closed
    assert np.linalg.norm(smoothed[0] - smoothed[-1]) > 0


def test_smoothing_preserves_centroid() -> None:
    points = noisy_circle()
    smoothed = smooth_closed_contour(points, sigma_px=2.0, periodic=True)
    assert np.allclose(points.mean(axis=0), smoothed.mean(axis=0), atol=0.5)


def test_known_polygon_area_and_perimeter() -> None:
    square = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    assert polygon_area(square) == pytest.approx(100.0)
    assert closed_perimeter(square) == pytest.approx(40.0)
    assert mean_spacing(square) == pytest.approx(10.0)


@needs_cv2
def test_segment_contour_cleanup_roundtrip() -> None:
    cfg = load_config()
    mask = np.zeros((80, 120), dtype=bool)
    mask[20:60, 20:100] = True
    mask[30:35, 40:45] = False  # hole to be filled
    result = process_mask(mask, cfg)
    assert result.cleaned_mask.any()
    assert result.cleaned_mask[32, 42]  # hole filled
    assert len(result.raw_contour) > 10
    assert result.resampled_contour.shape == (200, 2)
    assert result.perimeter_px == pytest.approx(2 * (80 + 40), rel=0.1)


@needs_cv2
def test_process_mask_rejects_empty_mask() -> None:
    cfg = load_config()
    with pytest.raises(GeometryError):
        process_mask(np.zeros((20, 20), dtype=bool), cfg)
