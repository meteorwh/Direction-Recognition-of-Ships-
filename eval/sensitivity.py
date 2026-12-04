"""Sensitivity sweep: neighbourhood offset s x spatial weight lambda -> A_OA.

The paper fixes ``s = 5%`` and ``lambda_s = 0.3``; this script re-runs the
complete geometry stage on the same detections for every combination of
``s in {3%, 5%, 8%}`` and ``lambda in {0.1, 0.3, 1.0}`` and writes the A_OA grid
as CSV, so the reader can see how flat the operating point is.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from common.config import load_config, snapshot
from common.geometry_io import read_json, write_csv, write_json
from common.logging_utils import setup_logger
from common.runtime import ensure_dir, make_run_dir, set_global_seed
from eval.evaluate import (
    evaluate_predictions,
    load_detections,
    load_gt,
    predictions_from_json,
    run_geometry,
)

LOGGER_NAME = "sensitivity"


def sweep(
    config_path: str | None,
    detections_path: str | Path,
    split: str,
    out_dir: Path,
    logger,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Evaluate every (spatial weight, offset ratio) combination."""
    base = load_config(config_path)
    weights = [float(value) for value in base["eval.sensitivity.spatial_weights"]]
    offsets = [float(value) for value in base["eval.sensitivity.offset_ratios"]]
    gt = load_gt(base)

    rows: list[dict[str, Any]] = []
    for weight in weights:
        cfg_weight = load_config(
            config_path, [f"segment.features.spatial_weight={weight}"]
        )
        detections = load_detections(cfg_weight, detections_path, split)
        for offset in offsets:
            cfg = load_config(
                config_path,
                [
                    f"segment.features.spatial_weight={weight}",
                    f"orientation.kappa.offset_ratio={offset}",
                ],
            )
            tag = f"w{weight:g}_s{offset:g}"
            predictions_path = out_dir / f"predictions_{tag}.json"
            run_geometry(cfg, detections, predictions_path, split=split, limit=limit)
            predictions = predictions_from_json(predictions_path)
            summary, _ = evaluate_predictions(cfg, gt, predictions, split=split)
            rows.append(
                {
                    "spatial_weight": weight,
                    "offset_ratio": offset,
                    "offset_percent": round(offset * 100, 2),
                    "accuracy_pct": round(float(summary["accuracy_pct"]), 4),
                    "n_correct": summary["n_correct"],
                    "n_total": summary["n_total"],
                    "n_degenerate": summary["n_degenerate"],
                }
            )
            logger.info("lambda=%.2f s=%.2f%% -> A_OA=%.2f%%", weight, offset * 100,
                        summary["accuracy_pct"])
    return rows


def pivoted(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reshape the long table into one row per spatial weight (paper grid)."""
    weights = sorted({row["spatial_weight"] for row in rows})
    offsets = sorted({row["offset_ratio"] for row in rows})
    lookup = {(row["spatial_weight"], row["offset_ratio"]): row["accuracy_pct"] for row in rows}
    table = []
    for weight in weights:
        row: dict[str, Any] = {"spatial_weight": weight}
        for offset in offsets:
            row[f"A_OA@{offset * 100:g}%"] = lookup.get((weight, offset))
        table.append(row)
    return table


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--detections", required=True, help="detections JSON (test split)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=None, help="limit images (debug)")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    set_global_seed(int(cfg["project.seed"]), bool(cfg["project.deterministic"]))
    run_dir = make_run_dir(cfg, "sensitivity", args.run_id)
    snapshot(cfg, run_dir, argv)
    logger = setup_logger(LOGGER_NAME, run_dir / "sensitivity.log", cfg["project.log_level"])

    out_dir = ensure_dir(run_dir / "geometry")
    rows = sweep(args.config, args.detections, args.split, out_dir, logger, limit=args.limit)
    write_csv(run_dir / "sensitivity_long.csv", rows)
    write_csv(run_dir / "sensitivity_grid.csv", pivoted(rows))
    write_json(run_dir / "sensitivity.json", {"rows": rows, "grid": pivoted(rows)})
    print(json.dumps(pivoted(rows), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
