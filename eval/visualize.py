"""Paper figures 3-6 and 8: crop -> mask -> axis -> bow, exported as 300 dpi PNG.

A figure is produced for each selected detection: four panels with the crop, the
segmented hull, the PCA axis with its two endpoints, and the final bow arrow.
Samples are taken from both ends of the ``delta_kappa`` distribution so that the
low-contrast (Fig. 8a) and high-contrast (Fig. 8b) cases are represented.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.config import load_config, snapshot
from common.geometry_io import read_json
from common.logging_utils import setup_logger
from common.runtime import ensure_dir, make_run_dir, resolve, set_global_seed

LOGGER_NAME = "visualize"


def select_samples(
    predictions: dict[str, Any],
    split: str,
    low_threshold: float,
    high_threshold: float,
    max_per_bucket: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pick the lowest/highest delta-kappa detections of one split."""
    entries = []
    for image in predictions["images"]:
        for det in image["detections"]:
            delta = det.get("delta_kappa")
            if delta is None:
                continue
            entries.append({"image_id": image["image_id"], **det})

    low = sorted(entries, key=lambda item: item["delta_kappa"])[:max_per_bucket]
    high = sorted(entries, key=lambda item: -item["delta_kappa"])[:max_per_bucket]
    low = [item for item in low if item["delta_kappa"] < low_threshold]
    high = [item for item in high if item["delta_kappa"] > high_threshold]
    return low, high


def _setup_matplotlib(dpi: int):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["figure.dpi"] = dpi
    plt.rcParams["savefig.dpi"] = dpi
    return plt


def render_sample(
    cfg,
    image_path: Path,
    detection: dict[str, Any],
    out_path: Path,
    dpi: int,
) -> dict[str, Any]:
    """Run the geometry stage for one detection and render its four panels."""
    import cv2

    from geometry.contour import process_mask
    from geometry.orientation import estimate_bow
    from geometry.segment import segment_roi

    plt = _setup_matplotlib(dpi)
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    bbox = detection["bbox"]
    segmentation = segment_roi(image, bbox, cfg)
    contour = process_mask(segmentation.mask, cfg)
    orientation = estimate_bow(segmentation.mask, contour.resampled_contour, cfg)

    roi = segmentation.roi
    mask = segmentation.mask
    points = contour.smoothed_contour
    axis = orientation.axis
    center = orientation.center
    reach = 0.5 * max(roi.shape[:2])
    line = np.stack([center - reach * axis, center + reach * axis])

    figure, axes = plt.subplots(1, 4, figsize=(13, 3.2), constrained_layout=True)
    axes[0].imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    axes[0].set_title("(a) crop")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("(b) K-means hull")

    axes[2].imshow(mask, cmap="gray", alpha=0.35)
    axes[2].plot(points[:, 0], points[:, 1], "-", linewidth=float(cfg["visualize.line_width"]),
                 color="tab:blue")
    axes[2].plot(line[:, 0], line[:, 1], "--", linewidth=float(cfg["visualize.line_width"]),
                 color="tab:green")
    for endpoint in orientation.endpoints:
        axes[2].plot(endpoint[0], endpoint[1], "o", markersize=float(cfg["visualize.marker_size"]),
                     color="tab:red")
    axes[2].set_title("(c) PCA axis & endpoints")

    axes[3].imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    axes[3].plot(points[:, 0], points[:, 1], "-", linewidth=float(cfg["visualize.line_width"]),
                 color="tab:cyan")
    bow = orientation.bow_point
    axes[3].annotate(
        "",
        xy=(bow[0], bow[1]),
        xytext=(center[0], center[1]),
        arrowprops={"arrowstyle": "-|>", "color": "tab:red", "linewidth": 2.0},
    )
    axes[3].plot(bow[0], bow[1], "o", markersize=float(cfg["visualize.marker_size"]),
                 color="tab:red")
    axes[3].set_title("(d) bow (red arrow)")

    for axis_handle in axes:
        axis_handle.set_xticks([])
        axis_handle.set_yticks([])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        out_path,
        dpi=dpi,
        format=str(cfg["visualize.format"]),
        bbox_inches="tight",
        pad_inches=float(cfg["visualize.pad_inches"]),
    )
    plt.close(figure)
    return {
        "image_id": detection["image_id"],
        "det_index": detection.get("det_index"),
        "delta_kappa": orientation.delta_kappa,
        "aspect_ratio": orientation.eigen_ratio,
        "degenerate": orientation.degenerate,
        "figure": str(out_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--predictions", required=True, help="predictions_test.json")
    parser.add_argument("--split", default="test")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    set_global_seed(int(cfg["project.seed"]), bool(cfg["project.deterministic"]))
    run_dir = make_run_dir(cfg, "figures", args.run_id)
    snapshot(cfg, run_dir, argv)
    logger = setup_logger(LOGGER_NAME, run_dir / "visualize.log", cfg["project.log_level"])

    payload = read_json(args.predictions)
    low, high = select_samples(
        payload,
        args.split,
        float(cfg["visualize.delta_kappa_low"]),
        float(cfg["visualize.delta_kappa_high"]),
        int(cfg["visualize.max_examples_per_bucket"]),
    )
    images_dir = resolve(cfg["paths.dataset_root"]) / str(cfg["data.raw.images"])
    file_names = {
        image["image_id"]: image.get("file_name") for image in read_json(
            resolve(cfg["data.gt.output_dir"]) / str(cfg["data.gt.orientations"])
        )["images"]
    }
    out_dir = ensure_dir(run_dir / "png")
    dpi = int(cfg["visualize.dpi"])
    written = []
    for bucket, items in (("low_delta_kappa", low), ("high_delta_kappa", high)):
        for index, detection in enumerate(items):
            image_id = detection["image_id"]
            out_path = out_dir / f"{bucket}_{index:02d}_{image_id}.png"
            try:
                written.append(
                    render_sample(cfg, images_dir / file_names[image_id], detection, out_path, dpi)
                )
            except Exception as exc:  # pragma: no cover - depends on data
                logger.warning("could not render %s: %s", image_id, exc)
    logger.info("wrote %d figures to %s", len(written), out_dir)
    print(json.dumps({"figures": written}, indent=2))
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
