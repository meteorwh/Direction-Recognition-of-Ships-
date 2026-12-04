"""Table 3: stage-wise ablation.

Two of the three variants cannot produce bow/stern polarity at all, so their
orientation accuracy is the theoretical chance level (50%), exactly as the paper
states; they are flagged ``measured = False`` so that no reader mistakes them for
measurements.  Their frame rates *are* measured with the same timing protocol as
the full pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from common.config import Config, load_config, snapshot
from common.geometry_io import read_json, write_csv
from common.logging_utils import setup_logger
from common.runtime import make_run_dir, set_global_seed
from eval.evaluate import load_gt, measure_fps

LOGGER_NAME = "ablation"

VARIANT_TEXT = {
    "baseline": ("Y", "", "", "detector only"),
    "model_a": ("Y", "Y", "", "detector + K-means"),
    "model_b": ("Y", "Y", "Y", "full pipeline"),
}


def build_table(
    cfg: Config,
    model_b: dict[str, Any],
    fps: dict[str, float | None],
) -> list[dict[str, Any]]:
    """Assemble the ablation rows from the measured full-pipeline result."""
    chance = float(cfg["eval.ablation.chance_accuracy"])
    chance_measured = bool(cfg["eval.ablation.chance_is_measured"])
    rows = []
    for variant in list(cfg["eval.ablation.variants"]):
        detection, kmeans, pca, description = VARIANT_TEXT.get(
            variant, ("?", "?", "?", variant)
        )
        if variant == "model_b":
            accuracy = float(model_b["accuracy_pct"])
            measured = True
        else:
            accuracy = chance
            measured = chance_measured
        rows.append(
            {
                "Model Variant": variant,
                "Description": description,
                "YOLOv5s Detection": detection,
                "K-means Segmentation": kmeans,
                "PCA & Endpoint Descriptor": pca,
                "Orientation Acc. (%)": accuracy,
                "Acc. measured": measured,
                "FPS": fps.get(variant),
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--result", required=True, help="result_test.json of the full pipeline")
    parser.add_argument("--weights", default=None, help="detector checkpoint for FPS timing")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--skip-fps", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="limit FPS images (debug)")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    set_global_seed(int(cfg["project.seed"]), bool(cfg["project.deterministic"]))
    run_dir = make_run_dir(cfg, "ablation", args.run_id)
    snapshot(cfg, run_dir, argv)
    logger = setup_logger(LOGGER_NAME, run_dir / "ablation.log", cfg["project.log_level"])

    model_b = read_json(args.result)
    fps: dict[str, float | None] = {}
    if not args.skip_fps and args.weights:
        gt = load_gt(cfg)
        for variant in ("baseline", "model_a", "model_b"):
            try:
                timing = measure_fps(cfg, args.weights, gt, split=args.split, variant=variant,
                                     limit=args.limit)
                fps[variant] = round(float(timing["fps"]), 2)
                logger.info("%s: %.2f FPS", variant, fps[variant])
            except Exception as exc:  # pragma: no cover - GPU specific
                logger.warning("FPS measurement failed for %s: %s", variant, exc)
                fps[variant] = None

    rows = build_table(cfg, model_b, fps)
    write_csv(run_dir / "table3_ablation.csv", rows)
    for row in rows:
        print(
            f"{row['Model Variant']:<10} acc={row['Orientation Acc. (%)']:.2f}% "
            f"({'' if row['Acc. measured'] else 'chance, not measured'}) fps={row['FPS']}"
        )
    print(json.dumps({"table": str(run_dir / 'table3_ablation.csv')}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
