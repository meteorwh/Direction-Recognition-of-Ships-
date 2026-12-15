"""Unit tests for the scoring core of ``eval/evaluate.py`` (pure NumPy)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from common.config import load_config
from eval.evaluate import (
    Detection,
    GTInstance,
    Prediction,
    aggregate_seeds,
    box_iou,
    compute_map50,
    evaluate_predictions,
    is_bow_correct,
    match_detections,
)


def gt_instance(instance_id: str, bbox, center, axis, sign, image_id="img1") -> GTInstance:
    return GTInstance(
        image_id=image_id,
        instance_id=instance_id,
        split="test",
        bbox=np.asarray(bbox, dtype=float),
        center=np.asarray(center, dtype=float),
        long_axis=np.asarray(axis, dtype=float),
        bow_end_sign=sign,
    )


def prediction(det_index: int, bbox, bow_point, sign, *, image_id="img1", delta=0.5,
               aspect=3.0, degenerate=False) -> Prediction:
    return Prediction(
        image_id=image_id,
        det_index=det_index,
        bbox=np.asarray(bbox, dtype=float),
        score=0.9,
        bow_end_sign=sign,
        bow_point=np.asarray(bow_point, dtype=float),
        center=np.asarray(bbox, dtype=float).reshape(2, 2).mean(axis=0),
        axis=np.array([1.0, 0.0]),
        kappa=np.array([sign * delta, 0.0]),
        delta_kappa=delta,
        degenerate=degenerate,
        reason="kappa_tie" if degenerate else None,
        aspect_ratio=aspect,
    )


def test_box_iou() -> None:
    assert box_iou(np.array([0, 0, 10, 10]), np.array([0, 0, 10, 10])) == 1.0
    assert box_iou(np.array([0, 0, 10, 10]), np.array([20, 20, 30, 30])) == 0.0
    assert box_iou(np.array([0, 0, 10, 10]), np.array([5, 0, 15, 10])) == pytest.approx(1 / 3)


def test_match_detections_greedy_prefers_high_score() -> None:
    gt = [np.array([0, 0, 10, 10]), np.array([50, 50, 60, 60])]
    det = [np.array([50, 50, 60, 60]), np.array([0, 0, 10, 10])]
    pairs = match_detections(gt, det, [0.2, 0.9], 0.5, "greedy_score")
    assert pairs == [(0, 1), (1, 0)]


def test_match_detections_rejects_low_iou() -> None:
    gt = [np.array([0, 0, 10, 10])]
    det = [np.array([8, 8, 18, 18])]
    assert match_detections(gt, det, [0.9], 0.5, "greedy_score") == []


def test_bow_correctness_end_sign() -> None:
    cfg = load_config()
    instance = gt_instance("a", [40, 40, 60, 60], [50, 50], [1, 0], +1)
    front = prediction(0, [40, 40, 60, 60], [80, 50], +1)
    back = prediction(0, [40, 40, 60, 60], [20, 50], -1)
    assert is_bow_correct(instance, front, "end_sign", 30.0) is True
    assert is_bow_correct(instance, back, "end_sign", 30.0) is False


def test_bow_correctness_requires_known_gt() -> None:
    instance = gt_instance("a", [40, 40, 60, 60], [50, 50], [1, 0], 0)
    pred = prediction(0, [40, 40, 60, 60], [80, 50], +1)
    assert is_bow_correct(instance, pred, "end_sign", 30.0) is False


def test_bow_correctness_axis_angle_criterion() -> None:
    instance = gt_instance("a", [40, 40, 60, 60], [50, 50], [1, 0], +1)
    pred = prediction(0, [40, 40, 60, 60], [80, 50], +1)
    assert is_bow_correct(instance, pred, "axis_angle", 30.0) is True
    assert is_bow_correct(instance, pred, "axis_angle", 0.0) is True
    pred.axis = np.array([0.0, 1.0])
    assert is_bow_correct(instance, pred, "axis_angle", 30.0) is False


def test_evaluate_predictions_counts_missed_instances() -> None:
    cfg = load_config()
    gt = {
        "images": [
            {
                "image_id": "img1", "split": "test", "file_name": "img1.bmp",
                "width": 200, "height": 100,
                "instances": [
                    {"instance_id": "img1_0", "bbox": [40, 40, 60, 60], "center": [50, 50],
                     "long_axis": [1, 0], "bow_end_sign": 1},
                    {"instance_id": "img1_1", "bbox": [100, 40, 120, 60], "center": [110, 50],
                     "long_axis": [1, 0], "bow_end_sign": -1},
                ],
            },
            {
                "image_id": "img2", "split": "test", "file_name": "img2.bmp",
                "width": 200, "height": 100,
                "instances": [
                    {"instance_id": "img2_0", "bbox": [40, 40, 60, 60], "center": [50, 50],
                     "long_axis": [1, 0], "bow_end_sign": 1},
                ],
            },
        ]
    }
    predictions = {
        "img1": [
            prediction(0, [40, 40, 60, 60], [58, 50], +1),          # correct
            prediction(1, [100, 40, 120, 60], [118, 50], +1),       # wrong end
        ],
        "img2": [],                                                  # missed
    }

    summary, rows = evaluate_predictions(cfg, gt, predictions, split="test")
    assert summary["n_total"] == 3
    assert summary["n_correct"] == 1
    assert summary["n_missed"] == 1
    assert summary["accuracy_pct"] == pytest.approx(100 / 3)
    assert len(rows) == 3
    assert [row["matched"] for row in rows] == [True, True, False]
    assert summary["failures"] == {"missed_detection": 1}


def test_evaluate_predictions_ignores_other_splits() -> None:
    cfg = load_config()
    gt = {
        "images": [
            {"image_id": "a", "split": "train", "file_name": "a.bmp", "width": 10, "height": 10,
             "instances": [{"instance_id": "a_0", "bbox": [0, 0, 5, 5], "center": [2, 2],
                            "long_axis": [1, 0], "bow_end_sign": 1}]},
            {"image_id": "b", "split": "test", "file_name": "b.bmp", "width": 10, "height": 10,
             "instances": [{"instance_id": "b_0", "bbox": [0, 0, 5, 5], "center": [2, 2],
                            "long_axis": [1, 0], "bow_end_sign": 1}]},
        ]
    }
    summary, rows = evaluate_predictions(cfg, gt, {}, split="test")
    assert summary["n_total"] == 1
    assert rows[0]["instance_id"] == "b_0"


def test_delta_kappa_strata() -> None:
    cfg = load_config()
    rows = []
    for index in range(10):
        low = index < 3
        rows.append(
            {
                "correct": (index % 2 == 0) if low else True,
                "matched": True,
                "delta_kappa": 0.05 if low else 0.5,
                "aspect_ratio": 3.0,
                "reason": None,
            }
        )
    from eval.evaluate import _delta_kappa_strata

    stats = _delta_kappa_strata(rows, 0.10)
    assert stats["n_low"] == 3
    assert stats["share_low_pct"] == pytest.approx(30.0)
    assert stats["error_rate_low_pct"] == pytest.approx(100 / 3)
    assert stats["error_rate_rest_pct"] == pytest.approx(0.0)


def test_aggregate_seeds_combines_standard_errors() -> None:
    results = [{"accuracy_pct": value} for value in (90.0, 92.0, 94.0)]
    summary = aggregate_seeds(results, n_instances=1228, ddof=1)
    assert summary["accuracy_mean_pct"] == pytest.approx(92.0)
    assert summary["accuracy_std_pct"] == pytest.approx(2.0)
    assert summary["se_seed_pct"] == pytest.approx(2.0 / math.sqrt(3), rel=1e-6)
    expected_binomial = math.sqrt(0.92 * 0.08 / 1228) * 100
    assert summary["se_binomial_pct"] == pytest.approx(expected_binomial, rel=1e-6)
    assert summary["se_combined_pct"] == pytest.approx(
        math.hypot(summary["se_seed_pct"], expected_binomial), rel=1e-6
    )


def test_map50_simple_cases() -> None:
    gt = {"images": [{"image_id": "i", "split": "test", "file_name": "i.bmp",
                      "width": 100, "height": 100,
                      "instances": [{"instance_id": "i_0", "bbox": [0, 0, 10, 10],
                                     "center": [5, 5], "long_axis": [1, 0],
                                     "bow_end_sign": 1}]}]}
    true_positive = {"i": [Detection("i", 0, np.array([0.0, 0, 10, 10]), 0.9)]}
    assert compute_map50(gt, true_positive, "test", 0.5) == pytest.approx(100.0)

    false_positive = {"i": [Detection("i", 0, np.array([50.0, 50, 60, 60]), 0.9)]}
    assert compute_map50(gt, false_positive, "test", 0.5) == pytest.approx(0.0)

    # a high-score FP before a lower-score TP halves the precision at full recall
    mixed = {"i": [Detection("i", 0, np.array([50.0, 50, 60, 60]), 0.95),
                   Detection("i", 1, np.array([0.0, 0, 10, 10]), 0.5)]}
    assert compute_map50(gt, mixed, "test", 0.5) == pytest.approx(50.0)


def test_degenerate_and_tie_predictions_count_as_errors() -> None:
    """Section 2.3.4 of the revised manuscript: ties/degeneracies are errors.

    Even when the fallback endpoint happens to point to the reference bow, a
    degenerate prediction must not be scored as correct.
    """
    cfg = load_config()
    gt = {
        "images": [
            {
                "image_id": "i", "split": "test", "file_name": "i.bmp",
                "width": 100, "height": 100,
                "instances": [
                    {"instance_id": "i_0", "bbox": [40, 40, 60, 60], "center": [50, 50],
                     "long_axis": [1, 0], "bow_end_sign": 1},
                ],
            }
        ]
    }
    predictions = {
        "i": [prediction(0, [40, 40, 60, 60], [58, 50], +1, degenerate=True)],
    }
    summary, rows = evaluate_predictions(cfg, gt, predictions, split="test")
    assert summary["n_correct"] == 0
    assert summary["n_degenerate"] == 1
    assert summary["n_ties"] == 1
    assert rows[0]["correct"] is False
    assert rows[0]["reason"] == "kappa_tie"


def test_empty_predictions_yield_zero_accuracy() -> None:
    cfg = load_config()
    gt = {"images": [{"image_id": "i", "split": "test", "file_name": "i.bmp",
                      "width": 10, "height": 10,
                      "instances": [{"instance_id": "i_0", "bbox": [0, 0, 5, 5],
                                     "center": [2, 2], "long_axis": [1, 0],
                                     "bow_end_sign": 1}]}]}
    summary, _ = evaluate_predictions(cfg, gt, {}, split="test")
    assert summary["accuracy_pct"] == 0.0
    assert summary["n_missed"] == 1
