"""Stage 3: PCA longitudinal axis and endpoint angular-descriptor bow/stern call.

The hull mask defines a covariance matrix; its dominant eigenvector ``u1`` is
the longitudinal axis.  The two extreme projections of the mask pixels onto
``u1`` are snapped to the nearest contour points (``P1``, ``P2``).  At each
endpoint two chords of arc length ``s`` are drawn to the contour points found
``s`` pixels away on both sides, and

    D = |a x b| / |a . b|              (tan form, manuscript Eq. 6; code field kappa)

or, when ``orientation.kappa.formula == "sin"``,

    D = |a x b| / (|a| |b|)            (normalised sine form; not used in the paper)

is evaluated.  The manuscript's major revision calls this dimensionless
endpoint angular descriptor ``D_i`` (Eq. 6); the public implementation keeps the
field name ``kappa`` for backward compatibility with earlier releases.  Both
chords start at the endpoint and follow the two sides of the hull, so the angle
``theta`` between them is the opening angle of that end.  ``D = |tan theta|``
therefore ranks the angle closer to 90 degrees highest; supplementary angles
(60 vs 120 degrees) give the same value, so the score is not monotone in
sharpness and is not a curvature per unit arc length.  The endpoint with the
larger value is the bow when the difference exceeds the tie tolerance.

Degenerate endpoints (``|v1 . v2|`` near zero, i.e. ``theta`` near 90 degrees,
or zero-length chords) and ties do not drop the instance: a fixed fallback (the
min-projection end) is returned together with ``degenerate=True`` so the log can
explain why.  The evaluator counts these cases as errors, as stated in Section
2.3.4 of the manuscript.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from common.config import Config
from common.errors import GeometryError
from common.logging_utils import FailureReason
from geometry.contour import closed_perimeter, mean_spacing


@dataclass
class PcaResult:
    """Second-order description of the hull mask."""

    center: np.ndarray        # (2,)
    axis: np.ndarray          # (2,) unit vector along the larger eigenvalue
    eigenvalues: np.ndarray   # (2,) descending
    eigen_ratio: float        # lambda1 / lambda2
    span_px: float            # projection range of the mask pixels on the axis
    n_pixels: int


@dataclass
class KappaValue:
    """Angular descriptor at one endpoint."""

    kappa: float
    angle_deg: float
    degenerate: bool
    reason: str | None


@dataclass
class OrientationResult:
    """Bow/stern decision for one detected ship."""

    center: np.ndarray
    axis: np.ndarray
    eigenvalues: np.ndarray
    eigen_ratio: float
    span_px: float
    endpoints: np.ndarray        # (2, 2): P1 (min projection), P2 (max projection)
    endpoint_indices: np.ndarray  # (2,) indices into the resampled contour
    kappa: np.ndarray            # (2,) kappa at P1, P2 (NaN when undefined)
    angles_deg: np.ndarray       # (2,) turn angle at P1, P2
    bow_end_index: int           # 0 -> P1, 1 -> P2
    bow_point: np.ndarray
    bow_vector: np.ndarray       # unit vector from centre towards the bow
    delta_kappa: float
    degenerate: bool
    fallback_used: bool
    reason: str | None
    offset_px: float
    n_pixels: int


def _canonical_sign(axis: np.ndarray) -> np.ndarray:
    """Fix the arbitrary eigenvector sign so JSON output is reproducible."""
    axis = np.asarray(axis, dtype=np.float64)
    if axis[0] < 0 or (abs(axis[0]) <= 1e-12 and axis[1] < 0):
        return -axis
    return axis


def mask_coordinates(mask: np.ndarray) -> np.ndarray:
    """Return the ``(x, y)`` coordinates of all true pixels of an ``H x W`` mask."""
    ys, xs = np.nonzero(np.asarray(mask) > 0)
    return np.column_stack([xs, ys]).astype(np.float64)


def pca_axis(mask: np.ndarray, cfg: Config) -> PcaResult:
    """Centroid, covariance eigen-decomposition and longitudinal span of a mask."""
    pca_cfg = cfg.section("orientation.pca")
    min_pixels = int(pca_cfg["min_pixels"])
    coords = mask_coordinates(mask)
    if len(coords) < min_pixels:
        raise GeometryError(FailureReason.PCA_DEGENERATE, f"{len(coords)} hull pixels")

    center = coords.mean(axis=0)
    centered = coords - center
    covariance = centered.T @ centered / float(len(coords))
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - defensive
        raise GeometryError(FailureReason.PCA_ERROR, str(exc)) from exc

    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    axis = _canonical_sign(eigenvectors[:, order[0]])
    lambda1 = float(max(eigenvalues[0], 0.0))
    lambda2 = float(max(eigenvalues[1], 0.0))
    epsilon = float(pca_cfg["eigen_epsilon"])
    ratio = lambda1 / max(lambda2, epsilon)

    projections = centered @ axis
    span = float(projections.max() - projections.min())
    if ratio < 1.0 + epsilon:
        raise GeometryError(FailureReason.PCA_DEGENERATE, f"eigen ratio {ratio:.6f}")
    return PcaResult(
        center=center,
        axis=axis,
        eigenvalues=np.array([lambda1, lambda2]),
        eigen_ratio=ratio,
        span_px=span,
        n_pixels=len(coords),
    )


def nearest_contour_index(contour: np.ndarray, point: np.ndarray) -> int:
    """Index of the contour point closest to *point* (ties: lowest index)."""
    distances = np.linalg.norm(contour - point, axis=1)
    return int(np.argmin(distances))


def axis_endpoints(
    coords: np.ndarray,
    axis: np.ndarray,
    contour: np.ndarray,
) -> tuple[int, int]:
    """Indices of the contour points closest to the two extreme projections."""
    projections = coords @ axis
    min_pixel = coords[int(np.argmin(projections))]
    max_pixel = coords[int(np.argmax(projections))]
    index_min = nearest_contour_index(contour, min_pixel)
    index_max = nearest_contour_index(contour, max_pixel)
    if index_min == index_max:
        raise GeometryError(FailureReason.ENDPOINT_DEGENERATE, "both extremes snap to one contour point")
    return index_min, index_max


def kappa_at(
    contour: np.ndarray,
    index: int,
    offset_px: float,
    spacing_px: float,
    formula: str,
    min_chord_px: float,
    min_abs_dot: float,
    orthogonal_margin_deg: float,
) -> KappaValue:
    """Angular descriptor at ``contour[index]`` using chords of arc length ``s``.

    The two chord points are ``index -/+ k`` with ``k = round(s / spacing)``, so
    the descriptor is defined in arc length rather than in contour samples.
    """
    points = np.asarray(contour, dtype=np.float64)
    n = len(points)
    if n < 5:
        raise GeometryError(FailureReason.CONTOUR_TOO_SHORT, f"{n} points")

    step = int(round(float(offset_px) / max(float(spacing_px), 1e-9)))
    step = max(step, 1)
    if 2 * step >= n:
        step = (n - 1) // 2
    if step < 1:
        return KappaValue(float("nan"), float("nan"), True, FailureReason.ENDPOINT_DEGENERATE.value)

    point = points[index % n]
    left = points[(index - step) % n]
    right = points[(index + step) % n]
    v1 = left - point
    v2 = right - point
    norm1 = float(np.linalg.norm(v1))
    norm2 = float(np.linalg.norm(v2))
    if min(norm1, norm2) < float(min_chord_px):
        return KappaValue(float("nan"), float("nan"), True, FailureReason.KAPPA_UNDEFINED.value)

    cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0]))
    dot = float(v1[0] * v2[0] + v1[1] * v2[1])
    # v1 and v2 both start at the endpoint and follow the two sides of the hull,
    # so their angle theta is the opening angle of that end.  D = |tan theta| is
    # the manuscript's Eq. (6); supplementary angles give the same value, and the
    # larger score is the angle closer to 90 degrees (not the sharper end).
    # Near theta = 90 degrees the tangent is ill-conditioned, which is the case
    # flagged as degenerate.
    chord_deg = math.degrees(math.atan2(cross, dot))

    if formula == "sin":
        kappa = cross / (norm1 * norm2)
        return KappaValue(float(kappa), float(chord_deg), False, None)
    if formula == "tan":
        if abs(dot) <= float(min_abs_dot):
            return KappaValue(float("nan"), float(chord_deg), True,
                              FailureReason.KAPPA_ILL_CONDITIONED.value)
        if abs(chord_deg - 90.0) < float(orthogonal_margin_deg):
            return KappaValue(float("nan"), float(chord_deg), True,
                              FailureReason.KAPPA_ILL_CONDITIONED.value)
        return KappaValue(float(cross / abs(dot)), float(chord_deg), False, None)
    raise ValueError(f"orientation.kappa.formula must be tan|sin, got {formula!r}")


def estimate_bow(
    mask: np.ndarray,
    contour: np.ndarray,
    cfg: Config,
    spacing_px: float | None = None,
    perimeter_px: float | None = None,
) -> OrientationResult:
    """Estimate the bow end of one hull.

    ``contour`` must be the resampled, uniformly spaced closed contour produced
    by :func:`geometry.contour.process_mask`.  ``spacing_px`` is the nominal
    sampling step ``P / 200`` of the smoothed contour and ``perimeter_px`` is
    that smoothed perimeter ``P``; both are taken from the
    :class:`geometry.contour.ContourResult` by the caller.  When they are omitted
    (unit tests, external callers) they are measured on the resampled polygon
    itself.
    """
    kappa_cfg = cfg.section("orientation.kappa")
    degenerate_cfg = cfg.section("orientation.degenerate")
    points = np.asarray(contour, dtype=np.float64)
    if len(points) < int(cfg["contour.min_contour_points"]):
        raise GeometryError(FailureReason.CONTOUR_TOO_SHORT, f"{len(points)} samples")

    pca = pca_axis(mask, cfg)
    coords = mask_coordinates(mask)
    index_min, index_max = axis_endpoints(coords, pca.axis, points)

    perimeter = closed_perimeter(points) if perimeter_px is None else float(perimeter_px)
    # s = min(max(0.05 L, 5 px), P/4)   (manuscript Eq. 11)
    offset_px = max(
        float(kappa_cfg["offset_ratio"]) * pca.span_px,
        float(kappa_cfg["offset_min_px"]),
    )
    offset_px = min(offset_px, float(kappa_cfg["max_offset_ratio"]) * perimeter)
    # sample offset m = round(s / (P / 200)), minimum one (manuscript Eq. 12)
    spacing = mean_spacing(points) if spacing_px is None else float(spacing_px)

    values = [
        kappa_at(
            points,
            index,
            offset_px,
            spacing,
            str(kappa_cfg["formula"]),
            float(degenerate_cfg["min_chord_px"]),
            float(degenerate_cfg["min_abs_dot"]),
            float(degenerate_cfg["orthogonal_margin_deg"]),
        )
        for index in (index_min, index_max)
    ]
    kappas = np.array([value.kappa for value in values], dtype=np.float64)
    angles = np.array([value.angle_deg for value in values], dtype=np.float64)
    endpoints = np.stack([points[index_min], points[index_max]])
    degenerate = any(value.degenerate for value in values)
    fallback = False
    reason: str | None = next((v.reason for v in values if v.reason), None)

    if degenerate:
        fallback = True
        bow_end_index = 0 if str(degenerate_cfg["fallback_end"]) == "min_projection" else 1
    elif abs(kappas[0] - kappas[1]) <= float(degenerate_cfg["kappa_tie_epsilon"]):
        fallback = True
        degenerate = True
        reason = FailureReason.KAPPA_TIE.value
        bow_end_index = 0 if str(degenerate_cfg["fallback_end"]) == "min_projection" else 1
    else:
        bow_end_index = 0 if kappas[0] > kappas[1] else 1

    bow_point = endpoints[bow_end_index]
    direction = bow_point - pca.center
    along = float(np.dot(direction, pca.axis))
    if abs(along) <= 1e-12:
        bow_vector = pca.axis * (1.0 if bow_end_index == 1 else -1.0)
    else:
        bow_vector = pca.axis * math.copysign(1.0, along)

    delta = float(abs(kappas[0] - kappas[1]))
    return OrientationResult(
        center=pca.center,
        axis=pca.axis,
        eigenvalues=pca.eigenvalues,
        eigen_ratio=pca.eigen_ratio,
        span_px=pca.span_px,
        endpoints=endpoints,
        endpoint_indices=np.array([index_min, index_max], dtype=np.int64),
        kappa=kappas,
        angles_deg=angles,
        bow_end_index=int(bow_end_index),
        bow_point=bow_point,
        bow_vector=bow_vector,
        delta_kappa=delta,
        degenerate=bool(degenerate),
        fallback_used=bool(fallback),
        reason=reason,
        offset_px=float(offset_px),
        n_pixels=pca.n_pixels,
    )


def orientation_summary(result: OrientationResult) -> dict[str, Any]:
    """Compact, JSON-serialisable description used in per-instance logs."""

    def _round(value: float) -> float | None:
        return None if not math.isfinite(value) else round(float(value), 6)

    return {
        "aspect_ratio": round(result.eigen_ratio, 4),
        "span_px": round(result.span_px, 3),
        "offset_px": round(result.offset_px, 3),
        "kappa1": _round(result.kappa[0]),
        "kappa2": _round(result.kappa[1]),
        "angle1_deg": _round(result.angles_deg[0]),
        "angle2_deg": _round(result.angles_deg[1]),
        "delta_kappa": _round(result.delta_kappa),
        "bow_end_index": result.bow_end_index,
        "bow_point": [round(float(v), 3) for v in result.bow_point],
        "degenerate": result.degenerate,
        "fallback_used": result.fallback_used,
        "reason": result.reason,
    }
