"""Table 3: stage-wise outputs and measured throughput.

The major revision of the manuscript removed the orientation-accuracy column
(and the earlier 50% chance entries) from this table: only Model B produces a bow
prediction, so orientation accuracy is reported by ``eval/evaluate.py``
(manuscript Eq. 14), while this table reports what each configuration outputs and
how fast it runs.  The columns mirror the manuscript:

    Configuration | Processing included | Output | FPS | ms/frame

``ms/frame`` is ``1000 / FPS`` computed from the unrounded throughput, as stated
in the table footnote.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Sequence

from common.config import Config, load_config, snapshot
from common.geometry_io import read_json, write_csv
from common.logging_utils import setup_logger
from common.runtime import make_run_dir, set_global_seed
from eval.evaluate import load_gt, measure_fps

LOGGER_NAME = "ablation"

# (processing included, output) per configuration, as in Table 3.
VARIANT_TEXT = {
    "baseline": ("YOLOv5s detection", "Horizontal box"),
    "model_a": ("Baseline and clustering", "Candidate region"),
    "model_b": ("Model A, PCA and endpoint comparison", "Predicted bow end"),
}
VARIANT_LABEL = {"baseline": "Baseline", "model_a": "Model A", "model_b": "Model B"}


def build_table(cfg: Config, fps: dict[str, float | None]) -> list[dict[str, Any]]:
    """Assemble the Table 3 rows from the measured (unrounded) throughputs."""
    rows = []
    for variant in list(cfg["eval.ablation.variants"]):
        processing, output = VARIANT_TEXT.get(variant, (variant, "?"))
        value = fps.get(variant)
        rows.append(
            {
                "Configuration": VARIANT_LABEL.get(variant, variant),
                "Processing included": processing,
                "Output": output,
                "FPS": None if value is None else round(float(value), 2),
                "ms/frame": None if value is None else round(1000.0 / float(value), 2),
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--result", default=None,
                        help="optional result_test.json of the full pipeline (accuracy, Eq. 14)")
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

    fps: dict[str, float | None] = {}
    if not args.skip_fps and args.weights:
        gt = load_gt(cfg)
        for variant in ("baseline", "model_a", "model_b"):
            try:
                timing = measure_fps(cfg, args.weights, gt, split=args.split, variant=variant,
                                     limit=args.limit)
                fps[variant] = float(timing["fps"])  # keep unrounded for 1000/FPS
                logger.info("%s: %.2f FPS, %.2f ms/frame", variant, fps[variant],
                            1000.0 / fps[variant])
            except Exception as exc:  # pragma: no cover - GPU specific
                logger.warning("FPS measurement failed for %s: %s", variant, exc)
                fps[variant] = None

    rows = build_table(cfg, fps)
    write_csv(run_dir / "table3_ablation.csv", rows)

    summary: dict[str, Any] = {
        "table": str(run_dir / "table3_ablation.csv"),
        "rows": rows,
    }
    if args.result:
        model_b = read_json(args.result)
        summary["model_b_orientation_accuracy_pct"] = float(model_b["accuracy_pct"])
        summary["model_b_result"] = str(args.result)
        logger.info("Model B orientation accuracy (Eq. 14): %.2f%%",
                    summary["model_b_orientation_accuracy_pct"])
    (run_dir / "ablation_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for row in rows:
        print(
            f"{row['Configuration']:<9} {row['Output']:<18} "
            f"fps={row['FPS']} ms/frame={row['ms/frame']}"
        )
    print(json.dumps({"table": summary["table"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
