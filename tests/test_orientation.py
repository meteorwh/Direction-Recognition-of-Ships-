"""Unit tests for ``geometry/orientation.py`` on synthetic hulls.

Every shape is generated analytically (ellipse, pointed hull, corner with a
known turning angle), so the tests verify the mathematics rather than a
particular image.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from common.config import load_config
from common.errors import GeometryError
from geometry.orientation import (
    estimate_bow,
    kappa_at,
    pca_axis,
)


def ellipse_mask(a: float = 100.0, b: float = 30.0, pad: int = 20) -> np.ndarray:
    width = int(2 * a + 2 * pad)
    height = int(2 * b + 2 * pad)
    ys, xs = np.mgrid[0:height, 0:width]
    cx, cy = width / 2.0, height / 2.0
    return ((xs - cx) / a) ** 2 + ((ys - cy) / b) ** 2 <= 1.0


def ellipse_contour(a: float = 100.0, b: float = 30.0, pad: int = 20, n: int = 720) -> np.ndarray:
    width = int(2 * a + 2 * pad)
    height = int(2 * b + 2 * pad)
    cx, cy = width / 2.0, height / 2.0
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([cx + a * np.cos(angles), cy + b * np.sin(angles)])


def _bezier(p0, p1, p2, n: int = 60) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n)[:, None]
    p0, p1, p2 = (np.asarray(p, dtype=float) for p in (p0, p1, p2))
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t**2 * p2


def teardrop_contour() -> np.ndarray:
    """Rounded stern on the left, tapered bow on the right (symmetric in y)."""
    angles = np.linspace(math.pi / 2, 3 * math.pi / 2, 97)
    stern = np.column_stack([40 + 20 * np.cos(angles), 50 + 20 * np.sin(angles)])
    upper = _bezier((40, 30), (95, 38), (120, 50))[1:]
    lower = _bezier((120, 50), (95, 62), (40, 70))[1:]
    return np.vstack([stern, upper, lower])


def rasterise(points: np.ndarray, size=(160, 110)) -> np.ndarray:
    image = Image.new("L", size, 0)
    ImageDraw.Draw(image).polygon([tuple(p) for p in points], fill=255)
    return np.asarray(image) > 0


def test_pca_axis_of_ellipse() -> None:
    cfg = load_config()
    result = pca_axis(ellipse_mask(100, 30), cfg)
    assert result.axis == pytest.approx(np.array([1.0, 0.0]), abs=1e-6)
    # variance of a uniformly filled ellipse: a^2/4 and b^2/4
    assert result.eigen_ratio == pytest.approx((100 / 30) ** 2, rel=0.02)
    assert result.span_px == pytest.approx(200.0, abs=2.0)


def test_pca_axis_is_sign_canonical() -> None:
    cfg = load_config()
    # same ellipse, but shifted so that no assumption about the eigenvector
    # sign from the solver can leak into the output
    mask = np.flipud(np.fliplr(ellipse_mask(100, 30)))
    assert pca_axis(mask, cfg).axis == pytest.approx(np.array([1.0, 0.0]), abs=1e-6)


def test_pca_rejects_circle() -> None:
    cfg = load_config()
    with pytest.raises(GeometryError) as excinfo:
        pca_axis(ellipse_mask(40, 40), cfg)
    assert excinfo.value.reason == "pca_degenerate"


def test_kappa_matches_known_turning_angle() -> None:
    """Two chords 60 degrees apart at the endpoint: kappa = tan(60) / sin(60)."""
    contour = np.zeros((20, 2), dtype=float)
    contour[0] = (0.0, 0.0)
    contour[18] = (5 * math.cos(math.radians(-30)), 5 * math.sin(math.radians(-30)))
    contour[2] = (5 * math.cos(math.radians(30)), 5 * math.sin(math.radians(30)))

    tan_value = kappa_at(contour, 0, offset_px=2.0, spacing_px=1.0, formula="tan",
                         min_chord_px=1.0, min_abs_dot=1e-6, orthogonal_margin_deg=2.0)
    assert tan_value.angle_deg == pytest.approx(60.0, abs=1e-6)
    assert tan_value.kappa == pytest.approx(math.tan(math.radians(60.0)), rel=1e-6)
    assert tan_value.degenerate is False

    sin_value = kappa_at(contour, 0, offset_px=2.0, spacing_px=1.0, formula="sin",
                         min_chord_px=1.0, min_abs_dot=1e-6, orthogonal_margin_deg=2.0)
    assert sin_value.kappa == pytest.approx(math.sin(math.radians(60.0)), rel=1e-6)


def test_supplementary_chord_angles_have_equal_descriptor() -> None:
    """|tan 60| == |tan 120|: the manuscript's D ranks angles, not sharpness."""
    def make(angle_deg: float) -> np.ndarray:
        contour = np.zeros((20, 2), dtype=float)
        contour[0] = (0.0, 0.0)
        half = math.radians(angle_deg / 2.0)
        contour[18] = (5 * math.cos(half), -5 * math.sin(half))
        contour[2] = (5 * math.cos(half), 5 * math.sin(half))
        return contour

    value_60 = kappa_at(make(60.0), 0, offset_px=2.0, spacing_px=1.0, formula="tan",
                        min_chord_px=1.0, min_abs_dot=1e-6, orthogonal_margin_deg=2.0)
    value_120 = kappa_at(make(120.0), 0, offset_px=2.0, spacing_px=1.0, formula="tan",
                         min_chord_px=1.0, min_abs_dot=1e-6, orthogonal_margin_deg=2.0)
    assert value_60.angle_deg == pytest.approx(60.0, abs=1e-6)
    assert value_120.angle_deg == pytest.approx(120.0, abs=1e-6)
    assert value_60.kappa == pytest.approx(value_120.kappa, rel=1e-9)
    assert value_60.kappa == pytest.approx(math.tan(math.radians(60.0)), rel=1e-6)


def test_kappa_flags_right_angle_as_degenerate_for_tan() -> None:
    contour = np.zeros((20, 2), dtype=float)
    contour[0] = (0.0, 0.0)
    contour[18] = (-5.0, 0.0)
    contour[2] = (0.0, 5.0)
    value = kappa_at(contour, 0, offset_px=2.0, spacing_px=1.0, formula="tan",
                     min_chord_px=1.0, min_abs_dot=1e-6, orthogonal_margin_deg=2.0)
    assert value.degenerate is True
    assert value.reason == "kappa_ill_conditioned"

    value = kappa_at(contour, 0, offset_px=2.0, spacing_px=1.0, formula="sin",
                     min_chord_px=1.0, min_abs_dot=1e-6, orthogonal_margin_deg=2.0)
    assert value.degenerate is False
    assert value.kappa == pytest.approx(1.0, rel=1e-6)


def test_bow_points_to_the_sharp_end() -> None:
    cfg = load_config()
    contour = teardrop_contour()
    mask = rasterise(contour)
    result = estimate_bow(mask, contour, cfg)

    assert result.axis[0] > 0
    assert result.kappa[1] > result.kappa[0]
    assert result.bow_end_index == 1
    assert result.bow_point[0] > 100.0          # the tapered end
    assert result.delta_kappa > 0.1
    assert result.degenerate is False


def test_bow_mirrors_with_the_shape() -> None:
    cfg = load_config()
    contour = teardrop_contour()
    mirrored = contour.copy()
    mirrored[:, 0] = 160.0 - mirrored[:, 0]
    mask = rasterise(mirrored)
    result = estimate_bow(mask, mirrored, cfg)

    assert result.bow_point[0] < 60.0           # now the tapered end is on the left
    assert result.kappa[0] > result.kappa[1]
    assert result.bow_end_index == 0


def test_degenerate_endpoint_uses_fixed_fallback() -> None:
    # a 45 degree ill-conditioning band makes the pointed bow endpoint degenerate
    cfg = load_config(None, ["orientation.degenerate.orthogonal_margin_deg=45.0"])
    contour = teardrop_contour()
    mask = rasterise(contour)
    result = estimate_bow(mask, contour, cfg)

    assert result.degenerate is True
    assert result.fallback_used is True
    assert result.bow_end_index == 0            # min-projection end by construction
    assert result.reason == "kappa_ill_conditioned"


def test_sine_formula_is_bounded() -> None:
    cfg = load_config(None, ["orientation.kappa.formula=sin"])
    contour = teardrop_contour()
    result = estimate_bow(rasterise(contour), contour, cfg)
    assert np.all(result.kappa[np.isfinite(result.kappa)] <= 1.0 + 1e-9)
