"""Stage 1b: run the trained detector, apply NMS and export per-image HBBs.

Inference is performed in-process through the vendored YOLOv5 API so that the
same function can be timed for the FPS protocol of ``eval/``.  Detections are
dumped at a low confidence threshold (``detect.infer.export_conf_thres``) so
that mAP50 can be computed from the same file; the reporting threshold
(``conf_thres = 0.3``) is applied later by the evaluator.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.config import Config, load_config, snapshot
from common.geometry_io import read_json, write_json
from common.logging_utils import FailureReason, FailureReport, setup_logger
from common.runtime import make_run_dir, resolve, set_global_seed

LOGGER_NAME = "infer_yolo"


def _import_yolov5(cfg: Config):
    """Put the vendored YOLOv5 tree on ``sys.path`` and import its inference API."""
    yolov5_dir = resolve(cfg["paths.yolov5_dir"])
    if not (yolov5_dir / "models" / "common.py").is_file():
        raise FileNotFoundError(f"vendored YOLOv5 not found at {yolov5_dir}")
    if str(yolov5_dir) not in sys.path:
        sys.path.insert(0, str(yolov5_dir))

    import cv2  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from models.common import DetectMultiBackend  # noqa: PLC0415
    from utils.augmentations import letterbox  # noqa: PLC0415
    from utils.general import non_max_suppression, scale_boxes  # noqa: PLC0415

    return {
        "cv2": cv2,
        "torch": torch,
        "DetectMultiBackend": DetectMultiBackend,
        "letterbox": letterbox,
        "nms": non_max_suppression,
        "scale_boxes": scale_boxes,
    }


def resolve_device(cfg: Config, api: dict[str, Any]) -> Any:
    """Map ``detect.train.device`` to a ``torch.device`` (CPU fallback with a warning)."""
    torch = api["torch"]
    requested = str(cfg["detect.train.device"])
    if requested.lower() == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{requested}" if requested.isdigit() else requested)


def load_detector(cfg: Config, weights: str | Path) -> tuple[Any, dict[str, Any], Any]:
    """Load a YOLOv5 checkpoint; returns ``(model, api, device)``."""
    api = _import_yolov5(cfg)
    device = resolve_device(cfg, api)
    path = Path(weights)
    if not path.is_file():
        raise FileNotFoundError(f"detector weights not found: {path}")
    model = api["DetectMultiBackend"](str(path), device=device, dnn=False, data=None, fp16=False)
    model.eval()
    return model, api, device


def detect_boxes(
    model: Any,
    api: dict[str, Any],
    image: np.ndarray,
    device: Any,
    cfg: Config,
) -> list[dict[str, Any]]:
    """Run one image through the detector and return NMS-filtered HBBs."""
    torch = api["torch"]
    infer_cfg = cfg.section("detect.infer")
    imgsz = int(infer_cfg["imgsz"])
    stride = int(getattr(model, "stride", 32))

    padded = api["letterbox"](image, imgsz, stride=stride, auto=True)[0]
    padded = padded.transpose((2, 0, 1))[::-1]  # BGR -> RGB, HWC -> CHW
    tensor = torch.from_numpy(np.ascontiguousarray(padded)).to(device).float() / 255.0
    tensor = tensor[None]

    with torch.no_grad():
        prediction = model(tensor, augment=False, visualize=False)
        detections = api["nms"](
            prediction,
            float(infer_cfg["export_conf_thres"]),
            float(infer_cfg["iou_thres"]),
            classes=list(infer_cfg["classes"]),
            agnostic=bool(infer_cfg["agnostic_nms"]),
            max_det=int(infer_cfg["max_det"]),
        )[0]

    height, width = image.shape[:2]
    results: list[dict[str, Any]] = []
    if detections is None or len(detections) == 0:
        return results

    detections[:, :4] = api["scale_boxes"](tensor.shape[2:], detections[:, :4], image.shape)
    for row in detections.cpu().numpy():
        x1, y1, x2, y2, score = (float(v) for v in row[:5])
        x1 = max(0.0, min(x1, width))
        x2 = max(0.0, min(x2, width))
        y1 = max(0.0, min(y1, height))
        y2 = max(0.0, min(y2, height))
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        results.append({"bbox": [x1, y1, x2, y2], "score": score})
    results.sort(key=lambda item: (-item["score"], item["bbox"][0], item["bbox"][1]))
    return results


def image_index(cfg: Config, gt: dict[str, Any], split: str) -> list[dict[str, Any]]:
    """Collect ``(image_id, path, size)`` for one split from the reference JSON."""
    images_dir = resolve(cfg["paths.dataset_root"]) / str(cfg["data.raw.images"])
    entries = []
    for image in gt["images"]:
        if image["split"] != split:
            continue
        path = images_dir / image["file_name"]
        entries.append(
            {
                "image_id": image["image_id"],
                "file_name": image["file_name"],
                "path": str(path),
                "width": image["width"],
                "height": image["height"],
            }
        )
    if not entries:
        raise ValueError(f"no images for split {split!r} in the reference JSON")
    return entries


def infer(
    cfg: Config,
    weights: str | Path,
    split: str,
    output_path: str | Path,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """Detect every image of *split* and write the detection JSON."""
    api = _import_yolov5(cfg)
    cv2 = api["cv2"]
    gt_path = resolve(cfg["data.gt.output_dir"]) / str(cfg["data.gt.orientations"])
    gt = read_json(gt_path)
    entries = image_index(cfg, gt, split)
    if limit is not None:
        entries = entries[:limit]

    model, api, device = load_detector(cfg, weights)
    report = FailureReport(Path(output_path).parent / "failure_report.json")
    logger = setup_logger(LOGGER_NAME)

    images = []
    started = time.time()
    for index, entry in enumerate(entries, start=1):
        image = cv2.imread(entry["path"])
        if image is None:
            report.add("detect", FailureReason.IMAGE_UNREADABLE, image_id=entry["image_id"],
                       detail=entry["path"])
            images.append({**{k: entry[k] for k in ("image_id", "file_name", "width", "height")},
                           "detections": []})
            continue
        try:
            detections = detect_boxes(model, api, image, device, cfg)
        except Exception as exc:  # pragma: no cover - GPU/driver specific
            report.add("detect", FailureReason.DETECTION_RUN_ERROR, image_id=entry["image_id"],
                       detail=str(exc))
            detections = []
        if not detections:
            report.add("detect", FailureReason.NO_DETECTION, image_id=entry["image_id"])
        images.append(
            {
                "image_id": entry["image_id"],
                "file_name": entry["file_name"],
                "width": entry["width"],
                "height": entry["height"],
                "detections": detections,
            }
        )
        if index % 50 == 0:
            logger.info("%d/%d images", index, len(entries))

    payload = {
        "schema_version": 1,
        "split": split,
        "weights": str(weights),
        "conf_thres_export": float(cfg["detect.infer.export_conf_thres"]),
        "iou_thres": float(cfg["detect.infer.iou_thres"]),
        "imgsz": int(cfg["detect.infer.imgsz"]),
        "images": images,
    }
    write_json(output_path, payload)
    report.save()
    summary = {
        "split": split,
        "images": len(images),
        "detections": sum(len(item["detections"]) for item in images),
        "seconds": round(time.time() - started, 2),
        "output": str(output_path),
        "failures": report.summary_line(),
    }
    logger.info("wrote %s (%d detections)", output_path, summary["detections"])
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python detect/infer_yolo.py --weights ... --split test``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--weights", required=True, help="trained checkpoint (best.pt)")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--output", default=None, help="detections JSON path")
    parser.add_argument("--limit", type=int, default=None, help="only the first N images (debug)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    set_global_seed(int(cfg["project.seed"]), bool(cfg["project.deterministic"]))
    run_dir = make_run_dir(cfg, "detect", args.run_id)
    snapshot(cfg, run_dir, sys.argv)

    output = args.output or str(run_dir / f"detections_{args.split}.json")
    summary = infer(cfg, args.weights, args.split, output, limit=args.limit)
    write_json(run_dir / "detect_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
