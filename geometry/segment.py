"""Stage 2: K-means++ segmentation of a detected ROI.

Each ROI pixel is described by ``f = [lambda_s * X, lambda_s * Y, I]`` where
``X, Y`` are spatial coordinates normalised to ``[0, 1]`` and ``I`` is the
normalised intensity.  K-means++ partitions the ROI into ``k = 3`` radiometric
modes; the largest connected component of the largest mode is the hull
candidate.  That rule is a heuristic (the paper says so explicitly), therefore
suspicious masks are only *flagged*, never removed: the evaluation denominator
must stay at all 1,228 test instances.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from common.config import Config
from common.errors import GeometryError
from common.logging_utils import FailureReason
from geometry.contour import to_gray


@dataclass
class SegmentResult:
    """Output of the segmentation stage for one detection."""

    roi: np.ndarray                # uint8 H x W x C crop
    mask: np.ndarray               # bool H x W, hull candidate
    labels: np.ndarray             # int32 H x W, K-means cluster index
    cluster_id: int                # cluster whose largest component was selected
    roi_box: tuple[int, int, int, int]   # x1, y1, x2, y2 in image coordinates
    mask_area: int
    roi_area: int
    border_touch_ratio: float
    suspect_border: bool
    suspect_area: bool
    n_clusters: int


def _cv2():
    import cv2

    return cv2


def crop_roi(
    image: np.ndarray,
    bbox: tuple[float, float, float, float] | list[float],
    margin_ratio: float,
    min_side_px: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop *bbox* plus a relative margin, clipped to the image.

    Returns ``(roi, (x1, y1, x2, y2))``; raises ``ROI_TOO_SMALL`` when the
    resulting crop is smaller than *min_side_px* on either side.
    """
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        raise GeometryError(FailureReason.ROI_TOO_SMALL, f"empty bbox {bbox}")
    margin_x = margin_ratio * (x2 - x1)
    margin_y = margin_ratio * (y2 - y1)
    ix1 = int(np.floor(np.clip(x1 - margin_x, 0, width)))
    iy1 = int(np.floor(np.clip(y1 - margin_y, 0, height)))
    ix2 = int(np.ceil(np.clip(x2 + margin_x, 0, width)))
    iy2 = int(np.ceil(np.clip(y2 + margin_y, 0, height)))
    if (ix2 - ix1) < min_side_px or (iy2 - iy1) < min_side_px:
        raise GeometryError(FailureReason.ROI_TOO_SMALL, f"crop {(ix2 - ix1, iy2 - iy1)}")
    return image[iy1:iy2, ix1:ix2], (ix1, iy1, ix2, iy2)


def build_features(roi: np.ndarray, cfg: Config) -> np.ndarray:
    """Build the ``N x 3`` pixel features ``[lambda*X, lambda*Y, I]``.

    ``spatial_norm == "max_side"`` divides both coordinates by ``max(W, H)`` so
    the aspect ratio of the ROI is preserved; ``"per_axis"`` divides X by W and
    Y by H so both sides span ``[0, 1]``.
    """
    features_cfg = cfg.section("segment.features")
    weight = float(features_cfg["spatial_weight"])
    norm = str(features_cfg["spatial_norm"])
    intensity_mode = str(features_cfg["intensity"])
    height, width = roi.shape[:2]

    ys, xs = np.mgrid[0:height, 0:width].astype(np.float64)
    if norm == "max_side":
        scale_x = scale_y = float(max(width, height))
    elif norm == "per_axis":
        scale_x, scale_y = float(max(width, 1)), float(max(height, 1))
    else:
        raise ValueError(f"segment.features.spatial_norm must be max_side|per_axis, got {norm!r}")

    if intensity_mode == "gray":
        intensity = to_gray(roi)
    elif intensity_mode == "bgr_mean":
        channels = roi[..., :3] if roi.ndim == 3 else roi[..., None]
        intensity = channels.astype(np.float64).mean(axis=2)
    else:
        raise ValueError(f"segment.features.intensity must be gray|bgr_mean, got {intensity_mode!r}")
    intensity = intensity / 255.0
    spatial_x = xs / max(scale_x, 1.0)
    spatial_y = ys / max(scale_y, 1.0)
    stacked = np.stack([weight * spatial_x, weight * spatial_y, intensity], axis=-1)
    return np.ascontiguousarray(stacked.reshape(-1, 3), dtype=np.float64)


def cluster_pixels(features: np.ndarray, cfg: Config) -> np.ndarray:
    """Run ``sklearn.cluster.KMeans`` with the configured (fixed) seed."""
    kmeans_cfg = cfg.section("segment.kmeans")
    try:
        from sklearn.cluster import KMeans
    except ImportError as exc:  # pragma: no cover - environment specific
        raise GeometryError(FailureReason.KMEANS_ERROR, "scikit-learn is not installed") from exc

    try:
        model = KMeans(
            n_clusters=int(kmeans_cfg["n_clusters"]),
            init=str(kmeans_cfg["init"]),
            n_init=int(kmeans_cfg["n_init"]),
            max_iter=int(kmeans_cfg["max_iter"]),
            tol=float(kmeans_cfg["tol"]),
            algorithm=str(kmeans_cfg["algorithm"]),
            random_state=int(kmeans_cfg["random_state"]),
        )
        return model.fit_predict(features).astype(np.int32)
    except Exception as exc:  # pragma: no cover - sklearn internals
        raise GeometryError(FailureReason.KMEANS_ERROR, str(exc)) from exc


def largest_component(mask: np.ndarray, connectivity: int) -> tuple[np.ndarray, int]:
    """Largest 8-connected component of a binary mask (ties: lowest label)."""
    cv2 = _cv2()
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    if not binary.any():
        return np.zeros_like(binary, dtype=bool), 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=connectivity)
    if count <= 1:
        return np.zeros_like(binary, dtype=bool), 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1  # argmax returns the first maximum => deterministic
    return labels == best, int(areas[best - 1])


def select_hull(labels: np.ndarray, cfg: Config) -> tuple[np.ndarray, int, int]:
    """Pick the cluster whose largest connected component is the largest.

    Returns ``(mask, cluster_id, component_area)``.
    """
    component_cfg = cfg.section("segment.component")
    connectivity = int(component_cfg["connectivity"])
    min_area = int(component_cfg["min_area_px"])
    n_clusters = int(cfg["segment.kmeans.n_clusters"])

    best_mask = np.zeros(labels.shape, dtype=bool)
    best_area = 0
    best_cluster = -1
    for cluster in range(n_clusters):
        candidate, area = largest_component(labels == cluster, connectivity)
        if area > best_area:
            best_area, best_mask, best_cluster = area, candidate, cluster

    if best_cluster < 0 or best_area == 0:
        raise GeometryError(FailureReason.EMPTY_MASK, "every cluster is empty")
    if best_area < min_area:
        raise GeometryError(FailureReason.MASK_TOO_SMALL, f"component area {best_area}")
    return best_mask, best_cluster, best_area


def border_touch_ratio(mask: np.ndarray) -> float:
    """Fraction of ROI border pixels that belong to the mask."""
    binary = np.asarray(mask) > 0
    if binary.size == 0:
        return 0.0
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    return float(border.mean())


def segment_roi(
    image: np.ndarray,
    bbox: tuple[float, float, float, float] | list[float],
    cfg: Config,
) -> SegmentResult:
    """Segment one detection: crop -> K-means++ -> largest component."""
    roi_cfg = cfg.section("segment.roi")
    roi, roi_box = crop_roi(
        image, bbox, float(roi_cfg["margin_ratio"]), int(roi_cfg["min_side_px"])
    )
    features = build_features(roi, cfg)
    flat_labels = cluster_pixels(features, cfg)
    labels = flat_labels.reshape(roi.shape[0], roi.shape[1])
    mask, cluster_id, mask_area = select_hull(labels, cfg)

    sanity = cfg.section("segment.sanity")
    ratio = border_touch_ratio(mask)
    roi_area = int(mask.size)
    return SegmentResult(
        roi=roi,
        mask=mask,
        labels=labels,
        cluster_id=cluster_id,
        roi_box=roi_box,
        mask_area=int(mask_area),
        roi_area=roi_area,
        border_touch_ratio=ratio,
        suspect_border=ratio > float(sanity["border_touch_ratio"]),
        suspect_area=(mask_area / max(roi_area, 1)) < float(sanity["min_mask_area_ratio"]),
        n_clusters=int(cfg["segment.kmeans.n_clusters"]),
    )


def segment_summary(result: SegmentResult) -> dict[str, Any]:
    """Compact, JSON-serialisable description used in per-instance logs."""
    return {
        "roi_box": list(result.roi_box),
        "cluster_id": result.cluster_id,
        "mask_area": result.mask_area,
        "roi_area": result.roi_area,
        "mask_area_ratio": round(result.mask_area / max(result.roi_area, 1), 4),
        "border_touch_ratio": round(result.border_touch_ratio, 4),
        "suspect_border": result.suspect_border,
        "suspect_area": result.suspect_area,
    }
