"""Unit tests for ``geometry/segment.py``.

Feature construction and the K-means wrapper are testable without OpenCV; the
connected-component selection is covered when ``cv2`` is available.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from common.config import load_config
from common.errors import GeometryError
from geometry.segment import build_features, cluster_pixels, crop_roi, segment_roi

HAS_CV2 = importlib.util.find_spec("cv2") is not None
needs_cv2 = pytest.mark.skipif(not HAS_CV2, reason="OpenCV is not installed")


def synthetic_image(height: int = 60, width: int = 100) -> np.ndarray:
    """Uniform bright rectangle on a dark sea background."""
    image = np.full((height, width, 3), 30, dtype=np.uint8)
    image[20:40, 20:80] = 220
    return image


def test_crop_roi_adds_margin_and_clips() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    roi, box = crop_roi(image, (50, 40, 100, 80), margin_ratio=0.05, min_side_px=8)
    assert box == (47, 38, 103, 82)
    assert roi.shape[:2] == (82 - 38, 103 - 47)

    # bbox touching the image border must be clipped, not padded
    _, clipped = crop_roi(image, (-10, -10, 30, 20), margin_ratio=0.5, min_side_px=4)
    assert clipped[0] == 0 and clipped[1] == 0


def test_crop_roi_rejects_tiny_boxes() -> None:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    with pytest.raises(GeometryError) as excinfo:
        crop_roi(image, (10, 10, 12, 12), margin_ratio=0.0, min_side_px=8)
    assert excinfo.value.reason == "roi_too_small"


def test_build_features_normalisation_and_weight() -> None:
    cfg = load_config()
    roi = np.full((40, 80, 3), 255, dtype=np.uint8)
    features = build_features(roi, cfg)
    assert features.shape == (40 * 80, 3)

    weight = float(cfg["segment.features.spatial_weight"])
    # intensity of a white ROI is exactly 1.0
    assert np.allclose(features[:, 2], 1.0)
    # X and Y divided by max(W, H) = 80, then scaled by lambda
    xs = features[:, 0].reshape(40, 80)
    ys = features[:, 1].reshape(40, 80)
    assert xs[0, 0] == pytest.approx(0.0)
    assert xs[0, 79] == pytest.approx(weight * 79 / 80)
    assert ys[39, 0] == pytest.approx(weight * 39 / 80)


def test_build_features_per_axis_mode() -> None:
    cfg = load_config(None, ["segment.features.spatial_norm=per_axis"])
    roi = np.zeros((40, 80, 3), dtype=np.uint8)
    features = build_features(roi, cfg)
    weight = float(cfg["segment.features.spatial_weight"])
    xs = features[:, 0].reshape(40, 80)
    ys = features[:, 1].reshape(40, 80)
    assert xs[0, 79] == pytest.approx(weight * 79 / 80)
    assert ys[39, 0] == pytest.approx(weight * 39 / 40)


def test_kmeans_is_deterministic_and_separates_three_modes() -> None:
    cfg = load_config()
    rng = np.random.default_rng(0)
    modes = np.repeat([[0.4, 0.4, 0.1], [0.5, 0.5, 0.5], [0.6, 0.6, 0.9]], 50, axis=0)
    features = modes + rng.normal(0, 0.005, modes.shape)

    labels_first = cluster_pixels(features, cfg)
    labels_second = cluster_pixels(features, cfg)
    assert np.array_equal(labels_first, labels_second)
    assert len(np.unique(labels_first)) == 3
    # each original mode maps to exactly one cluster
    for start in (0, 50, 100):
        assert len(np.unique(labels_first[start : start + 50])) == 1


@needs_cv2
def test_segment_roi_selects_the_bright_hull() -> None:
    cfg = load_config()
    image = synthetic_image()
    result = segment_roi(image, (20, 20, 80, 40), cfg)
    assert result.mask.sum() > 0
    # the mask must cover the bright rectangle, not the background
    mask_roi = result.mask
    ys, xs = np.nonzero(mask_roi)
    assert ys.min() >= 3 and xs.min() >= 3
    assert result.cluster_id in range(3)


@needs_cv2
def test_segment_roi_flags_border_contact() -> None:
    cfg = load_config()
    image = np.full((80, 120, 3), 200, dtype=np.uint8)  # all-bright ROI
    result = segment_roi(image, (10, 10, 110, 70), cfg)
    assert result.suspect_border is True
