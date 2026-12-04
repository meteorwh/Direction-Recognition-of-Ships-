"""Stage 1a: train YOLOv5 on the HRSC-2016 HBB labels.

The vendored official training script is invoked as a subprocess
(``cwd=third_party/yolov5``), so its ``utils``/``models`` packages never shadow
this repository's modules.  All settings come from ``configs/default.yaml``:
the CLI flags are mapped one-to-one, and the learning-rate / augmentation keys
(YOLOv5 v7 reads them from a *hypothesis* file, not from flags) are written into
a generated ``hyp.yaml`` derived from the shipped ``hyp.scratch-low.yaml`` so
that no YOLOv5 default silently overrides the paper's values.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

from common.config import Config, load_config, snapshot
from common.geometry_io import write_json
from common.logging_utils import FailureReason, FailureReport, setup_logger
from common.runtime import ensure_dir, make_run_dir, resolve, set_global_seed

LOGGER_NAME = "train_yolo"
BASE_HYP = Path("data") / "hyps" / "hyp.scratch-low.yaml"

# ``detect.train.*`` keys that YOLOv5 reads from the hypothesis file.
HYP_KEYS = (
    "lr0",
    "lrf",
    "momentum",
    "weight_decay",
    "warmup_epochs",
    "warmup_momentum",
    "warmup_bias_lr",
)
AUGMENT_KEYS = (
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "degrees",
    "translate",
    "scale",
    "shear",
    "perspective",
    "flipud",
    "fliplr",
    "mosaic",
    "mixup",
    "copy_paste",
)


def load_base_hyp(cfg: Config) -> dict[str, Any]:
    """Load the shipped YOLOv5 hypothesis file that supplies the loss weights."""
    path = resolve(cfg["paths.yolov5_dir"]) / BASE_HYP
    if not path.is_file():
        raise FileNotFoundError(f"YOLOv5 hypothesis file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping")
    return data


def build_hyp(cfg: Config, base_hyp: dict[str, Any]) -> dict[str, Any]:
    """Overlay the paper's optimisation and augmentation values on *base_hyp*."""
    hyp = dict(base_hyp)
    for key in HYP_KEYS:
        hyp[key] = float(cfg[f"detect.train.{key}"])
    for key in AUGMENT_KEYS:
        hyp[key] = float(cfg[f"detect.train.augment.{key}"])
    return hyp


def write_hyp(path: str | Path, hyp: dict[str, Any]) -> Path:
    """Write the resolved hypothesis file next to the run."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(hyp, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def build_train_command(
    cfg: Config,
    backbone: str,
    seed: int,
    data_yaml: Path,
    hyp_path: Path,
    project_dir: Path,
    name: str,
) -> list[str]:
    """Translate the configuration into a ``train.py`` command line."""
    yolov5_dir = resolve(cfg["paths.yolov5_dir"])
    train_cfg = cfg.section("detect.train")

    if bool(train_cfg["init_from_coco"]):
        weights: Path | None = resolve(cfg[f"detect.coco_weights.{backbone}"])
        if not weights.is_file():
            raise FileNotFoundError(
                f"COCO checkpoint for backbone {backbone!r} not found: {weights}. "
                "Download yolov5n/s/m/l.pt into weights/ (see README)."
            )
    else:
        weights = None

    command = [
        sys.executable,
        str(yolov5_dir / "train.py"),
        "--weights", str(weights) if weights is not None else "",
        "--cfg", str(cfg[f"detect.cfg.{backbone}"]),
        "--data", str(data_yaml),
        "--hyp", str(hyp_path),
        "--epochs", str(int(train_cfg["epochs"])),
        "--batch-size", str(int(train_cfg["batch"])),
        "--imgsz", str(int(train_cfg["imgsz"])),
        "--optimizer", str(train_cfg["optimizer"]),
        "--workers", str(int(train_cfg["workers"])),
        "--device", str(train_cfg["device"]),
        "--seed", str(int(seed)),
        "--patience", str(int(train_cfg["patience"])),
        "--save-period", str(int(train_cfg["save_period"])),
        "--project", str(project_dir),
        "--name", name,
        "--exist-ok",
    ]
    if bool(train_cfg["cos_lr"]):
        command.append("--cos-lr")
    if bool(train_cfg["rect"]):
        command.append("--rect")
    if bool(train_cfg["cache"]):
        command += ["--cache", "ram"]
    return command


def _stream(command: Sequence[str], cwd: Path, log_path: Path, logger) -> int:
    """Run *command*, mirroring its output to the console and to *log_path*."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command) + "\n")
        handle.flush()
        process = subprocess.Popen(
            list(command),
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        for line in process.stdout:
            handle.write(line)
            logger.debug(line.rstrip())
        return process.wait()


def train_one(
    cfg: Config,
    backbone: str,
    seed: int,
    data_yaml: Path,
    logger,
    report: FailureReport,
    project_dir: Path,
    hyp_root: Path,
) -> dict[str, Any]:
    """Train one (backbone, seed) pair and return its manifest entry."""
    if backbone not in list(cfg["detect.backbones"]):
        raise ValueError(f"unknown backbone {backbone!r}; expected one of {list(cfg['detect.backbones'])}")
    name = f"{backbone}_seed{seed}"
    hyp = build_hyp(cfg, load_base_hyp(cfg))
    hyp_path = write_hyp(hyp_root / f"{name}.yaml", hyp)
    command = build_train_command(cfg, backbone, seed, data_yaml, hyp_path, project_dir, name)

    logger.info("training %s", name)
    started = time.time()
    cwd = resolve(cfg["paths.yolov5_dir"])
    returncode = _stream(command, cwd, project_dir / name / "train.log", logger)
    duration = time.time() - started

    weights = project_dir / name / "weights" / "best.pt"
    entry = {
        "backbone": backbone,
        "seed": int(seed),
        "name": name,
        "command": command,
        "returncode": returncode,
        "duration_s": round(duration, 1),
        "weights": str(weights) if weights.is_file() else None,
    }
    if returncode != 0 or not weights.is_file():
        report.add(
            "train",
            FailureReason.DETECTOR_LOAD_ERROR if returncode == 0 else "training_failed",
            instance_id=f"{backbone}_seed{seed}",
            detail=f"returncode={returncode}, best.pt={'yes' if weights.is_file() else 'no'}",
        )
    else:
        logger.info("%s done in %.1f min", name, duration / 60.0)
    return entry


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: train every configured backbone/seed pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--backbones", nargs="+", default=None,
                        help="subset of backbones (default: all in the config)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="subset of seeds (default: all in the config)")
    parser.add_argument("--data", default=None, help="generated HRSC-2016 dataset yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    set_global_seed(int(cfg["project.seed"]), bool(cfg["project.deterministic"]))
    run_dir = make_run_dir(cfg, "train", args.run_id)
    snapshot(cfg, run_dir, sys.argv)
    logger = setup_logger(LOGGER_NAME, run_dir / "train.log", cfg["project.log_level"])
    report = FailureReport(run_dir / "failure_report.json")

    data_yaml = Path(args.data) if args.data else (
        resolve(cfg["data.yolo.output_dir"]) / str(cfg["data.yolo.dataset_yaml"])
    )
    if not data_yaml.is_file():
        raise SystemExit(f"dataset yaml not found: {data_yaml} (run data/prepare_hrsc.py first)")

    backbones = args.backbones or list(cfg["detect.backbones"])
    seeds = args.seeds or [int(s) for s in cfg["project.seeds"]]
    project_dir = ensure_dir(run_dir / "yolo")
    hyp_root = ensure_dir(run_dir / "hyp")

    entries = []
    for backbone in backbones:
        for seed in seeds:
            entries.append(
                train_one(cfg, backbone, seed, data_yaml, logger, report, project_dir, hyp_root)
            )
            write_json(run_dir / "train_manifest.json", {"runs": entries})

    report.save()
    logger.info("manifest: %s", run_dir / "train_manifest.json")
    print(json.dumps({"runs": len(entries), "failed": len(report)}, indent=2))
    return 0 if len(report) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
