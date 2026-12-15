"""End-to-end evaluation: bow-orientation accuracy, mAP50, FPS and strata.

The protocol is absolute: every annotated test instance counts, including the
ones the detector misses.  ``A_OA = N_correct / N_total`` with ``N_total`` taken
from the reference JSON (1,228 for the official test split), never from the
number of successful predictions.

Section 2.3.4 of the revised manuscript counts misses, missing regions,
undefined axes, degenerate endpoints and ties as errors.  The geometry stage may
still return a fallback endpoint for the last three (see
``geometry.orientation.estimate_bow``), but this evaluator deliberately scores
such a detection as incorrect regardless of where the fallback points.

The module separates three concerns so that the scoring core is unit-testable
without PyTorch/OpenCV:

* geometry inference (crop -> segment -> contour -> PCA), needs cv2/sklearn;
* matching + scoring + stratification, pure NumPy;
* timing, needs torch.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.config import Config, git_commit, load_config, snapshot
from common.geometry_io import read_json, to_jsonable, write_csv, write_json
from common.logging_utils import FailureReason, FailureReport, setup_logger
from common.runtime import make_run_dir, resolve, set_global_seed

LOGGER_NAME = "evaluate"


# --------------------------------------------------------------------------- types
@dataclass
class GTInstance:
    """One reference instance, flattened from ``bow_gt.json``."""

    image_id: str
    instance_id: str
    split: str
    bbox: np.ndarray
    center: np.ndarray
    long_axis: np.ndarray
    bow_end_sign: int


@dataclass
class Detection:
    """One detection, in image coordinates."""

    image_id: str
    det_index: int
    bbox: np.ndarray
    score: float


@dataclass
class Prediction:
    """One detection with its bow estimate."""

    image_id: str
    det_index: int
    bbox: np.ndarray
    score: float
    bow_end_sign: int
    bow_point: np.ndarray | None
    center: np.ndarray | None
    axis: np.ndarray | None
    kappa: np.ndarray
    delta_kappa: float
    degenerate: bool
    reason: str | None
    aspect_ratio: float
    mask_area: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- io
def load_gt(cfg: Config) -> dict[str, Any]:
    """Load the reference bow annotations produced by ``data/prepare_hrsc.py``."""
    path = resolve(cfg["data.gt.output_dir"]) / str(cfg["data.gt.orientations"])
    if not path.is_file():
        raise FileNotFoundError(f"reference annotations not found: {path}")
    return read_json(path)


def flatten_gt(gt: dict[str, Any], split: str) -> list[GTInstance]:
    """Flatten one split of the reference JSON into typed instances."""
    instances: list[GTInstance] = []
    for image in gt["images"]:
        if image["split"] != split:
            continue
        for item in image["instances"]:
            instances.append(
                GTInstance(
                    image_id=image["image_id"],
                    instance_id=item["instance_id"],
                    split=split,
                    bbox=np.asarray(item["bbox"], dtype=np.float64),
                    center=np.asarray(item["center"], dtype=np.float64),
                    long_axis=np.asarray(item["long_axis"], dtype=np.float64),
                    bow_end_sign=int(item["bow_end_sign"]),
                )
            )
    return instances


def load_detections(
    cfg: Config,
    path: str | Path,
    split: str,
    threshold: float | None = None,
) -> dict[str, list[Detection]]:
    """Load a detection JSON, keeping scores above *threshold*.

    Defaults to the reporting threshold (0.3).  mAP50 must instead be computed
    from the low-threshold dump (0.001), which is why the threshold is a
    parameter.
    """
    payload = read_json(path)
    cutoff = float(cfg["detect.infer.conf_thres"]) if threshold is None else float(threshold)
    per_image: dict[str, list[Detection]] = {}
    for image in payload["images"]:
        kept = []
        for index, det in enumerate(image["detections"]):
            if float(det["score"]) < cutoff:
                continue
            kept.append(
                Detection(
                    image_id=image["image_id"],
                    det_index=index,
                    bbox=np.asarray(det["bbox"], dtype=np.float64),
                    score=float(det["score"]),
                )
            )
        per_image[image["image_id"]] = kept
    return per_image


def predictions_from_json(path: str | Path) -> dict[str, list[Prediction]]:
    """Load a geometry-prediction JSON written by :func:`run_geometry`."""
    payload = read_json(path)
    per_image: dict[str, list[Prediction]] = {}
    for image in payload["images"]:
        items = []
        for det in image["detections"]:
            items.append(
                Prediction(
                    image_id=image["image_id"],
                    det_index=int(det["det_index"]),
                    bbox=np.asarray(det["bbox"], dtype=np.float64),
                    score=float(det["score"]),
                    bow_end_sign=int(det.get("bow_end_sign", 0)),
                    bow_point=_optional_vec(det.get("bow_point")),
                    center=_optional_vec(det.get("center")),
                    axis=_optional_vec(det.get("axis")),
                    kappa=np.asarray(det.get("kappa", [math.nan, math.nan]), dtype=np.float64),
                    delta_kappa=float(det.get("delta_kappa", math.nan)),
                    degenerate=bool(det.get("degenerate", True)),
                    reason=det.get("reason"),
                    aspect_ratio=float(det.get("aspect_ratio", math.nan)),
                    mask_area=int(det.get("mask_area", 0)),
                )
            )
        per_image[image["image_id"]] = items
    return per_image


def _optional_vec(value: Any) -> np.ndarray | None:
    return None if value is None else np.asarray(value, dtype=np.float64)


# ------------------------------------------------------------------ geometry run
def run_geometry(
    cfg: Config,
    detections: dict[str, list[Detection]],
    output_path: str | Path,
    *,
    split: str,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run segmentation + contour + PCA for every detection and dump the result."""
    import cv2  # noqa: PLC0415

    from geometry.contour import process_mask
    from geometry.orientation import estimate_bow, orientation_summary
    from geometry.segment import segment_roi, segment_summary

    logger = setup_logger(LOGGER_NAME + ".geometry")
    report = FailureReport(Path(output_path).parent / "failure_report_geometry.json")
    images_dir = resolve(cfg["paths.dataset_root"]) / str(cfg["data.raw.images"])
    gt = load_gt(cfg)

    images_out = []
    count = 0
    for image_meta in gt["images"]:
        if image_meta["split"] != split:
            continue
        if limit is not None and count >= limit:
            break
        count += 1
        image_id = image_meta["image_id"]
        dets = detections.get(image_id, [])
        if not dets:
            images_out.append({"image_id": image_id, "detections": []})
            continue
        image = cv2.imread(str(images_dir / image_meta["file_name"]))
        if image is None:
            report.add("geometry", FailureReason.IMAGE_UNREADABLE, image_id=image_id)
            images_out.append({"image_id": image_id, "detections": []})
            continue

        records = []
        for det in dets:
            record = {
                "det_index": det.det_index,
                "bbox": det.bbox.tolist(),
                "score": det.score,
                "bow_end_sign": 0,
                "bow_point": None,
                "center": None,
                "axis": None,
                "kappa": [None, None],
                "delta_kappa": None,
                "degenerate": True,
                "reason": None,
                "aspect_ratio": None,
                "mask_area": 0,
                "segment": None,
            }
            try:
                segmentation = segment_roi(image, det.bbox, cfg)
                record["segment"] = segment_summary(segmentation)
                record["mask_area"] = segmentation.mask_area
                contour = process_mask(segmentation.mask, cfg)
                if bool(cfg["contour.log_contours"]):
                    from geometry.contour import save_contours_npz

                    save_contours_npz(
                        Path(output_path).parent / "contours" / f"{image_id}_{det.det_index}.npz",
                        contour,
                    )
                orientation = estimate_bow(
                    segmentation.mask,
                    contour.resampled_contour,
                    cfg,
                    spacing_px=contour.spacing_px,
                    perimeter_px=contour.perimeter_px,
                )
                ox, oy = segmentation.roi_box[0], segmentation.roi_box[1]
                bow_point = orientation.bow_point + np.array([ox, oy])
                center = orientation.center + np.array([ox, oy])
                record.update(
                    {
                        # extras first, then the values that must stay in image
                        # coordinates (orientation_summary reports ROI-local ones)
                        **orientation_summary(orientation),
                        "bow_end_sign": int(
                            np.sign(np.dot(orientation.bow_point - orientation.center,
                                           orientation.axis))
                        ),
                        "bow_point": bow_point.tolist(),
                        "center": center.tolist(),
                        "axis": orientation.axis.tolist(),
                        "kappa": [None if not math.isfinite(v) else float(v)
                                  for v in orientation.kappa],
                        "delta_kappa": (
                            None if not math.isfinite(orientation.delta_kappa)
                            else float(orientation.delta_kappa)
                        ),
                        "degenerate": bool(orientation.degenerate),
                        "reason": orientation.reason,
                        "aspect_ratio": float(orientation.eigen_ratio),
                    }
                )
                if orientation.degenerate:
                    report.add("geometry", FailureReason.FALLBACK_USED, image_id=image_id,
                               instance_id=f"{image_id}_{det.det_index}",
                               detail=orientation.reason)
            except Exception as exc:
                reason = getattr(exc, "reason", FailureReason.GEOMETRY_ERROR.value)
                detail = getattr(exc, "detail", str(exc))
                report.add("geometry", reason, image_id=image_id,
                           instance_id=f"{image_id}_{det.det_index}", detail=detail)
                record["reason"] = reason
            records.append(record)
        images_out.append({"image_id": image_id, "detections": records})
        if count % 50 == 0:
            logger.info("%d images processed", count)

    payload = {
        "schema_version": 1,
        "split": split,
        "n_images": len(images_out),
        "images": images_out,
        "failure_summary": report.counts,
    }
    write_json(output_path, payload)
    report.save()
    logger.info("geometry predictions written to %s", output_path)
    return payload


# ------------------------------------------------------------------ pure scoring
def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two ``x1, y1, x2, y2`` boxes."""
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_detections(
    gt_boxes: Sequence[np.ndarray],
    det_boxes: Sequence[np.ndarray],
    scores: Sequence[float],
    iou_threshold: float,
    matching: str,
) -> list[tuple[int, int]]:
    """Assign detections to GT boxes; returns ``(gt_index, det_index)`` pairs.

    ``greedy_score`` walks the detections in descending confidence and gives
    each one the best still-unmatched GT box above the IoU threshold;
    ``hungarian`` maximises the total IoU with ``scipy.optimize``.
    """
    if not gt_boxes or not det_boxes:
        return []
    iou_matrix = np.zeros((len(gt_boxes), len(det_boxes)), dtype=np.float64)
    for gi, gt_box in enumerate(gt_boxes):
        for di, det_box in enumerate(det_boxes):
            iou_matrix[gi, di] = box_iou(gt_box, det_box)

    if matching == "greedy_score":
        pairs: list[tuple[int, int]] = []
        taken_gt: set[int] = set()
        for di in np.argsort(-np.asarray(scores, dtype=np.float64)):
            candidates = [
                gi for gi in range(len(gt_boxes))
                if gi not in taken_gt and iou_matrix[gi, di] >= iou_threshold
            ]
            if not candidates:
                continue
            best = max(candidates, key=lambda gi: (iou_matrix[gi, di], -gi))
            taken_gt.add(best)
            pairs.append((best, int(di)))
        return sorted(pairs)

    if matching == "hungarian":
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(-iou_matrix)
        return [
            (int(r), int(c)) for r, c in zip(rows, cols) if iou_matrix[r, c] >= iou_threshold
        ]

    raise ValueError(f"eval.detection.matching must be greedy_score|hungarian, got {matching!r}")


def is_bow_correct(
    gt: GTInstance,
    pred: Prediction,
    criterion: str,
    angle_threshold_deg: float,
) -> bool:
    """Decide whether the predicted bow end matches the reference bow end."""
    if gt.bow_end_sign not in (-1, 1) or pred.bow_end_sign not in (-1, 1):
        return False
    if pred.bow_point is None:
        return False

    if criterion == "end_sign":
        offset = np.asarray(pred.bow_point, dtype=np.float64) - gt.center
        projection = float(np.dot(offset, gt.long_axis))
        return int(np.sign(projection)) == gt.bow_end_sign

    if criterion == "axis_angle":
        if pred.axis is None:
            return False
        predicted = _unit(pred.axis) * pred.bow_end_sign
        reference = _unit(gt.long_axis) * gt.bow_end_sign
        cosine = float(np.clip(np.dot(predicted, reference), -1.0, 1.0))
        return math.degrees(math.acos(cosine)) <= angle_threshold_deg

    raise ValueError(f"eval.bow.criterion must be end_sign|axis_angle, got {criterion!r}")


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


def evaluate_predictions(
    cfg: Config,
    gt: dict[str, Any],
    predictions: dict[str, list[Prediction]],
    *,
    split: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score every reference instance of *split*.

    Returns ``(summary, per_instance_rows)``; the denominator is
    ``len(gt_instances)`` and never the number of matches.
    """
    instances = flatten_gt(gt, split)
    detection_cfg = cfg.section("eval.detection")
    bow_cfg = cfg.section("eval.bow")
    iou_threshold = float(detection_cfg["match_iou"])
    matching = str(detection_cfg["matching"])

    by_image: dict[str, list[GTInstance]] = {}
    for instance in instances:
        by_image.setdefault(instance.image_id, []).append(instance)

    rows: list[dict[str, Any]] = []
    for image_id, image_instances in by_image.items():
        image_predictions = predictions.get(image_id, [])
        gt_boxes = [inst.bbox for inst in image_instances]
        det_boxes = [pred.bbox for pred in image_predictions]
        scores = [pred.score for pred in image_predictions]
        pairs = match_detections(gt_boxes, det_boxes, scores, iou_threshold, matching)
        assignment = {gi: di for gi, di in pairs}

        for gi, instance in enumerate(image_instances):
            if gi not in assignment:
                rows.append(_row(instance, None, None, False, "missed_detection"))
                continue
            pred = image_predictions[assignment[gi]]
            iou = box_iou(instance.bbox, pred.bbox)
            correct = is_bow_correct(
                instance, pred, str(bow_cfg["criterion"]), float(bow_cfg["axis_angle_threshold_deg"])
            )
            # Revision of Section 2.3.4: degenerate endpoints and ties count as
            # errors even though the geometry stage returned a fallback point.
            if pred.degenerate:
                correct = False
            reason = pred.reason if pred.degenerate else None
            rows.append(_row(instance, pred, iou, correct, reason))

    return _summarise(cfg, rows, split, instances), rows


def _row(
    gt: GTInstance,
    pred: Prediction | None,
    iou: float | None,
    correct: bool,
    reason: str | None,
) -> dict[str, Any]:
    """One row of the per-instance result table."""
    kappa = pred.kappa if pred is not None else np.array([math.nan, math.nan])
    return {
        "image_id": gt.image_id,
        "instance_id": gt.instance_id,
        "matched": pred is not None,
        "det_index": pred.det_index if pred is not None else None,
        "score": pred.score if pred is not None else None,
        "iou": iou,
        "gt_bow_end_sign": gt.bow_end_sign,
        "pred_bow_end_sign": pred.bow_end_sign if pred is not None else None,
        "correct": bool(correct),
        "degenerate": bool(pred.degenerate) if pred is not None else True,
        "reason": reason,
        "delta_kappa": pred.delta_kappa if pred is not None else None,
        "aspect_ratio": pred.aspect_ratio if pred is not None else None,
        "kappa1": float(kappa[0]) if len(kappa) > 0 else None,
        "kappa2": float(kappa[1]) if len(kappa) > 1 else None,
    }


def _summarise(
    cfg: Config,
    rows: list[dict[str, Any]],
    split: str,
    instances: Sequence[GTInstance],
) -> dict[str, Any]:
    """Aggregate the per-instance table into the reported metrics."""
    n_total = len(instances)
    n_correct = sum(1 for row in rows if row["correct"])
    n_matched = sum(1 for row in rows if row["matched"])
    n_degenerate = sum(1 for row in rows if row["degenerate"] and row["matched"])
    n_ties = sum(1 for row in rows if row["reason"] == "kappa_tie")
    accuracy = 100.0 * n_correct / n_total if n_total else float("nan")

    reporting = cfg.section("eval.reporting")
    binomial_se = (
        math.sqrt((accuracy / 100.0) * (1.0 - accuracy / 100.0) / n_total) * 100.0
        if bool(reporting["binomial_se"]) and n_total
        else None
    )

    strata = cfg.section("eval.strata")
    delta_rows = _delta_kappa_strata(rows, float(strata["delta_kappa"]))
    aspect_rows = _aspect_strata(rows, [float(v) for v in strata["aspect_bins"]])

    summary = {
        "split": split,
        "n_total": n_total,
        "n_correct": n_correct,
        "n_matched": n_matched,
        "n_missed": n_total - n_matched,
        "n_degenerate": n_degenerate,
        "n_ties": n_ties,
        "n_undefined_gt": sum(1 for inst in instances if inst.bow_end_sign == 0),
        "accuracy_pct": accuracy,
        "binomial_se_pct": binomial_se,
        "strata": {"delta_kappa": delta_rows, "aspect_ratio": aspect_rows},
    }
    summary["failures"] = _reason_counts(rows)
    return summary


def _reason_counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        if not row["reason"]:
            continue
        key = str(row["reason"])
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _delta_kappa_strata(rows: Sequence[dict[str, Any]], threshold: float) -> dict[str, Any]:
    """Statistics for ``delta_kappa < threshold`` (paper: 0.10)."""
    total = len(rows)
    low = [row for row in rows if _finite(row["delta_kappa"]) and row["delta_kappa"] < threshold]
    high = [row for row in rows if _finite(row["delta_kappa"]) and row["delta_kappa"] >= threshold]
    unknown = [row for row in rows if not _finite(row["delta_kappa"])]

    errors = sum(1 for row in rows if not row["correct"])
    low_errors = sum(1 for row in low if not row["correct"])
    high_errors = sum(1 for row in high if not row["correct"])
    return {
        "threshold": threshold,
        "n_low": len(low),
        "share_low_pct": 100.0 * len(low) / total if total else float("nan"),
        "share_of_errors_pct": 100.0 * low_errors / errors if errors else float("nan"),
        "error_rate_low_pct": 100.0 * low_errors / len(low) if low else float("nan"),
        "error_rate_rest_pct": 100.0 * high_errors / len(high) if high else float("nan"),
        "n_unknown": len(unknown),
    }


def _aspect_strata(rows: Sequence[dict[str, Any]], bins: Sequence[float]) -> list[dict[str, Any]]:
    """A_OA grouped by the PCA eigenvalue ratio (aspect-ratio proxy)."""
    edges = list(bins) + [float("inf")]
    out = []
    for lower, upper in zip(edges[:-1], edges[1:]):
        group = [row for row in rows if _finite(row["aspect_ratio"]) and lower <= row["aspect_ratio"] < upper]
        if not group:
            continue
        correct = sum(1 for row in group if row["correct"])
        out.append(
            {
                "bin": f"[{lower:g}, {upper:g})" if math.isfinite(upper) else f"[{lower:g}, inf)",
                "lower": lower,
                "upper": None if not math.isfinite(upper) else upper,
                "n": len(group),
                "n_correct": correct,
                "accuracy_pct": 100.0 * correct / len(group),
            }
        )
    return out


def _finite(value: Any) -> bool:
    return value is not None and isinstance(value, (int, float)) and math.isfinite(value)


# ------------------------------------------------------------------------ mAP50
def compute_map50(
    gt: dict[str, Any],
    detections: dict[str, list[Detection]],
    split: str,
    iou_threshold: float,
) -> float:
    """Single-class AP50 with all-point interpolation (YOLOv5 convention)."""
    instances = flatten_gt(gt, split)
    by_image: dict[str, list[GTInstance]] = {}
    for instance in instances:
        by_image.setdefault(instance.image_id, []).append(instance)
    n_gt = len(instances)
    if n_gt == 0:
        return float("nan")

    records: list[tuple[float, bool]] = []
    for image_id, image_instances in by_image.items():
        dets = sorted(detections.get(image_id, []), key=lambda det: -det.score)
        if not dets:
            continue
        gt_boxes = [inst.bbox for inst in image_instances]
        taken: set[int] = set()
        for det in dets:
            best_iou, best_index = 0.0, -1
            for gi, gt_box in enumerate(gt_boxes):
                if gi in taken:
                    continue
                iou = box_iou(gt_box, det.bbox)
                if iou > best_iou:
                    best_iou, best_index = iou, gi
            if best_iou >= iou_threshold and best_index >= 0:
                taken.add(best_index)
                records.append((det.score, True))
            else:
                records.append((det.score, False))

    if not records:
        return 0.0
    records.sort(key=lambda item: -item[0])
    tp = np.cumsum([1 if hit else 0 for _, hit in records]).astype(np.float64)
    fp = np.cumsum([0 if hit else 1 for _, hit in records]).astype(np.float64)
    recall = tp / n_gt
    precision = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    return float(np.sum((mrec[1:] - mrec[:-1]) * mpre[1:]) * 100.0)


# ---------------------------------------------------------------------- aggregate
def aggregate_seeds(
    results: Sequence[dict[str, Any]],
    n_instances: int,
    ddof: int = 1,
    combine_se: bool = True,
) -> dict[str, Any]:
    """Mean and sample std over seeds, plus the combined standard error.

    ``se_combined = sqrt(se_seed^2 + se_binomial^2)`` where the binomial term is
    ``sqrt(p(1-p)/n)``; this is the quantity the paper's descriptive backbone
    comparison needs in order to judge whether two backbones are separable.
    """
    accuracies = np.array([float(r["accuracy_pct"]) for r in results], dtype=np.float64)
    mean = float(accuracies.mean())
    std = float(accuracies.std(ddof=ddof)) if len(accuracies) > ddof else 0.0
    se_seed = std / math.sqrt(len(accuracies)) if len(accuracies) > 1 else 0.0
    p = mean / 100.0
    se_binomial = math.sqrt(p * (1.0 - p) / n_instances) * 100.0 if n_instances else 0.0
    combined = math.sqrt(se_seed**2 + se_binomial**2) if combine_se else se_seed

    maps = np.array([float(r.get("detection", {}).get("map50", math.nan)) for r in results])
    map_mean = float(np.nanmean(maps)) if np.isfinite(maps).any() else float("nan")
    map_std = float(np.nanstd(maps, ddof=ddof)) if np.isfinite(maps).sum() > ddof else 0.0
    return {
        "n_runs": len(results),
        "accuracy_mean_pct": mean,
        "accuracy_std_pct": std,
        "se_seed_pct": se_seed,
        "se_binomial_pct": se_binomial,
        "se_combined_pct": combined,
        "map50_mean_pct": map_mean,
        "map50_std_pct": map_std,
    }


# -------------------------------------------------------------------------- timing
def measure_fps(
    cfg: Config,
    weights: str | Path,
    gt: dict[str, Any],
    *,
    split: str,
    variant: str,
    limit: int | None = None,
) -> dict[str, Any]:
    """End-to-end FPS with the fixed protocol of ``eval.timing``.

    Images are decoded once (disk I/O is excluded from the timer), the pipeline
    is warmed up, then each timed iteration processes one image and, for the
    geometry variants, its first detection.
    """
    import time

    import cv2  # noqa: PLC0415
    import torch  # noqa: PLC0415

    from detect.infer_yolo import detect_boxes, load_detector
    from geometry.contour import process_mask
    from geometry.orientation import estimate_bow
    from geometry.segment import segment_roi

    timing = cfg.section("eval.timing")
    images_dir = resolve(cfg["paths.dataset_root"]) / str(cfg["data.raw.images"])
    model, api, device = load_detector(cfg, weights)

    frames = []
    for image_meta in gt["images"]:
        if image_meta["split"] != split:
            continue
        image = cv2.imread(str(images_dir / image_meta["file_name"]))
        if image is not None:
            frames.append(image)
        if limit is not None and len(frames) >= limit:
            break
    if not frames:
        raise RuntimeError("no readable test images for the timing protocol")

    # YOLOv5's own warm-up (three forwards) plus the fixed warm-up iterations
    # below; both happen before the timer starts.
    model.warmup(imgsz=(1, 3, int(cfg["detect.infer.imgsz"]), int(cfg["detect.infer.imgsz"])))

    def step(image: np.ndarray) -> None:
        detections = detect_boxes(model, api, image, device, cfg)
        if variant == "baseline" or not detections:
            return
        segmentation = segment_roi(image, detections[0]["bbox"], cfg)
        if variant == "model_a":
            return
        contour = process_mask(segmentation.mask, cfg)
        estimate_bow(segmentation.mask, contour.resampled_contour, cfg)

    for index in range(int(timing["warmup_iters"])):
        step(frames[index % len(frames)])
    if bool(timing["sync_cuda"]) and device.type == "cuda":
        torch.cuda.synchronize()

    iterations = int(timing["measure_iters"])
    started = time.perf_counter()
    for index in range(iterations):
        step(frames[index % len(frames)])
    if bool(timing["sync_cuda"]) and device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    fps = iterations / elapsed if elapsed > 0 else float("nan")
    return {
        "variant": variant,
        "fps": fps,
        "iterations": iterations,
        "warmup": int(timing["warmup_iters"]),
        "n_images": len(frames),
        "seconds": elapsed,
    }


# ---------------------------------------------------------------------------- cli
def evaluate_run(
    cfg: Config,
    detections_path: str | Path,
    *,
    split: str,
    run_dir: Path,
    limit: int | None = None,
) -> dict[str, Any]:
    """Geometry pass + scoring + artefacts for one detector checkpoint."""
    detections = load_detections(cfg, detections_path, split)
    map_detections = load_detections(
        cfg, detections_path, split, float(cfg["detect.infer.export_conf_thres"])
    )
    predictions_path = run_dir / f"predictions_{split}.json"
    run_geometry(cfg, detections, predictions_path, split=split, limit=limit)
    predictions = predictions_from_json(predictions_path)

    gt = load_gt(cfg)
    summary, rows = evaluate_predictions(cfg, gt, predictions, split=split)
    summary["detection"] = {
        "map50": compute_map50(
            gt, map_detections, split, float(cfg["detect.map.iou_thres"])
        )
    }
    summary["predictions"] = str(predictions_path)
    summary["detections"] = str(detections_path)
    summary["git_commit"] = git_commit()

    # Every incorrect instance is classified, so the denominator can never hide
    # a category of failure.
    report = FailureReport(run_dir / str(cfg["logging.failure_report"]))
    for row in rows:
        if row["correct"]:
            continue
        reason = row["reason"] or ("missed_detection" if not row["matched"] else "wrong_bow_end")
        report.add("eval", str(reason), image_id=row["image_id"], instance_id=row["instance_id"])
    report.save()
    summary["failure_report"] = str(report.path)
    write_csv(run_dir / f"instances_{split}.csv", rows)
    write_json(run_dir / f"result_{split}.json", summary)
    write_csv(
        run_dir / f"strata_delta_kappa_{split}.csv",
        [summary["strata"]["delta_kappa"]],
    )
    write_csv(
        run_dir / f"strata_aspect_{split}.csv",
        summary["strata"]["aspect_ratio"],
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--detections", required=False, default=None,
                        help="detections JSON produced by detect/infer_yolo.py")
    parser.add_argument("--split", default=None, choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--aggregate", nargs="+", default=None,
                        help="aggregate several result JSONs (mean +/- std)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    set_global_seed(int(cfg["project.seed"]), bool(cfg["project.deterministic"]))

    if args.aggregate:
        results = [read_json(path) for path in args.aggregate]
        summary = aggregate_seeds(
            results,
            int(cfg["eval.n_instances"]),
            int(cfg["eval.reporting.std_ddof"]),
            bool(cfg["eval.reporting.combine_se"]),
        )
        print(json.dumps(to_jsonable(summary), indent=2))
        return 0

    if not args.detections:
        raise SystemExit("--detections is required unless --aggregate is used")

    run_dir = make_run_dir(cfg, "evaluate", args.run_id)
    snapshot(cfg, run_dir, sys.argv)
    logger = setup_logger(LOGGER_NAME, run_dir / "evaluate.log", cfg["project.log_level"])
    split = args.split or str(cfg["eval.split"])
    summary = evaluate_run(cfg, args.detections, split=split, run_dir=run_dir, limit=args.limit)
    logger.info("A_OA = %.2f%% (%d/%d)", summary["accuracy_pct"], summary["n_correct"],
                summary["n_total"])
    print(json.dumps(to_jsonable(summary), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
