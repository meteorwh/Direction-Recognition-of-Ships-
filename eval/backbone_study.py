"""Table 4: backbone comparison (n/s/m/l) with seed and binomial standard errors.

Results are grouped by the ``<backbone>_seed<seed>`` run-directory naming
convention, so a full sweep can simply be evaluated into
``runs/evaluate/<backbone>_seed<seed>/result_test.json``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Sequence

from common.config import Config, load_config, snapshot
from common.geometry_io import read_json, write_csv
from common.logging_utils import setup_logger
from common.runtime import make_run_dir, resolve, set_global_seed
from eval.evaluate import aggregate_seeds

LOGGER_NAME = "backbone_study"
NAME_PATTERN = re.compile(r"(?P<backbone>[nsml])_seed(?P<seed>\d+)$")


def discover(root: str | Path) -> list[tuple[str, int, Path]]:
    """Find ``result_test.json`` files and parse backbone/seed from their folder."""
    found = []
    for path in sorted(Path(root).glob("*/result_test.json")):
        match = NAME_PATTERN.search(path.parent.name)
        if not match:
            continue
        found.append((match.group("backbone"), int(match.group("seed")), path))
    return found


def model_stats(cfg: Config, backbone: str) -> dict[str, float | None]:
    """Parameters (M) and GFLOPs of a YOLOv5 backbone, if torch/thop are present."""
    try:
        import torch  # noqa: PLC0415

        from models.yolo import Model  # noqa: PLC0415  (vendored YOLOv5)
        from thop import profile  # noqa: PLC0415
    except Exception:
        return {"params_m": None, "gflops": None}

    yolov5_dir = resolve(cfg["paths.yolov5_dir"])
    if str(yolov5_dir) not in sys.path:
        sys.path.insert(0, str(yolov5_dir))
    try:
        model = Model(str(yolov5_dir / str(cfg[f"detect.cfg.{backbone}"]))).eval()
        params = sum(parameter.numel() for parameter in model.parameters())
        example = torch.zeros(1, 3, int(cfg["detect.infer.imgsz"]), int(cfg["detect.infer.imgsz"]))
        flops, _ = profile(model, inputs=(example,), verbose=False)
        return {"params_m": round(params / 1e6, 2), "gflops": round(flops / 1e9, 2)}
    except Exception:
        return {"params_m": None, "gflops": None}


def build_rows(
    cfg: Config,
    grouped: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """One row per backbone with mean +/- sample std over seeds."""
    n_instances = int(cfg["eval.n_instances"])
    ddof = int(cfg["eval.reporting.std_ddof"])
    rows = []
    for backbone in list(cfg["detect.backbones"]):
        results = grouped.get(backbone)
        if not results:
            continue
        stats = aggregate_seeds(
            results, n_instances, ddof, bool(cfg["eval.reporting.combine_se"])
        )
        architecture = model_stats(cfg, backbone)
        rows.append(
            {
                "Backbone": f"YOLOv5{backbone}",
                "Params (M)": architecture["params_m"],
                "GFLOPs": architecture["gflops"],
                "Detection mAP50 (%)": (
                    f"{stats['map50_mean_pct']:.2f} ± {stats['map50_std_pct']:.2f}"
                ),
                "Orientation Acc. (%)": (
                    f"{stats['accuracy_mean_pct']:.2f} ± {stats['accuracy_std_pct']:.2f}"
                ),
                "se seed (%)": round(stats["se_seed_pct"], 3),
                "se binomial (%)": round(stats["se_binomial_pct"], 3),
                "se combined (%)": round(stats["se_combined_pct"], 3),
                "runs": stats["n_runs"],
                "FPS": None,
            }
        )
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--root", default="runs/evaluate", help="directory with <bb>_seed<k>/result_test.json")
    parser.add_argument("--fps-json", default=None, help="optional JSON {backbone: fps}")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    set_global_seed(int(cfg["project.seed"]), bool(cfg["project.deterministic"]))
    run_dir = make_run_dir(cfg, "backbone_study", args.run_id)
    snapshot(cfg, run_dir, argv)
    logger = setup_logger(LOGGER_NAME, run_dir / "backbone_study.log", cfg["project.log_level"])

    found = discover(args.root)
    if not found:
        raise SystemExit(f"no <backbone>_seed<seed>/result_test.json under {args.root}")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for backbone, seed, path in found:
        grouped.setdefault(backbone, []).append(read_json(path))
    rows = build_rows(cfg, grouped)

    if args.fps_json:
        fps = read_json(args.fps_json)
        for row in rows:
            row["FPS"] = fps.get(row["Backbone"].replace("YOLOv5", ""))

    write_csv(run_dir / "table4_backbones.csv", rows)
    logger.info("wrote %s", run_dir / "table4_backbones.csv")
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
