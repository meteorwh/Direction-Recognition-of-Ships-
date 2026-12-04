"""Build YOLO-format HBB labels and the reference bow-end annotations.

The official HRSC-2016 release stores one rotated box per ship
(``mbox_cx, mbox_cy, mbox_w, mbox_h, mbox_ang``) plus a manually clicked head
point (``header_x, header_y``).  This module

1. converts the rotated box into its axis-aligned hull (HBB) and writes the
   usual ``class cx cy w h`` YOLO label (single class ``ship``),
2. derives the reference bow end **only** from the head point: the vector
   ``g = header - box_center`` is projected on the box long axis and its sign
   tells which end of that axis is the bow,
3. never drops an instance: a missing or geometrically suspicious head point is
   written to ``gt_issues.csv`` and carried as ``bow_end_sign = 0`` (unknown),
   which still counts in the evaluation denominator.

No contour width, curvature or other shape cue is ever used to create the
reference label, so the evaluation cannot be circular with the method under
test.
"""

from __future__ import annotations

import argparse
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

from common.config import Config, load_config, snapshot
from common.geometry_io import write_csv, write_json
from common.logging_utils import FailureReason, FailureReport, setup_logger
from common.runtime import ensure_dir, make_run_dir, resolve, set_global_seed

LOGGER_NAME = "prepare_hrsc"
IMAGE_SUFFIXES = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff")
_EPS = 1e-9


# --------------------------------------------------------------------------- model
@dataclass
class RawObject:
    """One ``<HRSC_Object>`` exactly as parsed, angle still in its native unit."""

    class_id: str | None
    object_id: str | None
    cx: float
    cy: float
    w: float
    h: float
    angle: float
    header: tuple[float, float] | None
    header_fields_present: bool


@dataclass
class RawImage:
    """One annotation file with its split and image path."""

    image_id: str
    split: str
    xml_path: Path
    image_path: Path | None
    width: float
    height: float
    objects: list[RawObject] = field(default_factory=list)


@dataclass
class RotatedBox:
    """Rotated box with an explicit long/short side convention.

    ``w`` always lies along ``(cos a, sin a)`` and ``h`` along
    ``(-sin a, cos a)``; :meth:`long_axis` picks whichever side is longer, so
    annotations that store the short side first are handled identically.
    """

    cx: float
    cy: float
    w: float
    h: float
    angle_rad: float

    @property
    def corners(self) -> np.ndarray:
        """Corner coordinates in image pixels, shape ``(4, 2)``."""
        cos_a, sin_a = math.cos(self.angle_rad), math.sin(self.angle_rad)
        ex = np.array([cos_a, sin_a]) * (self.w / 2.0)
        ey = np.array([-sin_a, cos_a]) * (self.h / 2.0)
        centre = np.array([self.cx, self.cy])
        return np.stack([centre - ex - ey, centre + ex - ey, centre + ex + ey, centre - ex + ey])

    @property
    def long_axis(self) -> np.ndarray:
        """Unit vector along the longer side."""
        cos_a, sin_a = math.cos(self.angle_rad), math.sin(self.angle_rad)
        return np.array([cos_a, sin_a]) if self.w >= self.h else np.array([-sin_a, cos_a])

    @property
    def long_side(self) -> float:
        """Length of the longer side in pixels."""
        return float(max(self.w, self.h))

    @property
    def short_side(self) -> float:
        """Length of the shorter side in pixels."""
        return float(min(self.w, self.h))


@dataclass
class InstanceGT:
    """Reference annotation of one ship instance."""

    instance_id: str
    bbox: list[float]
    center: list[float]
    header_point: list[float] | None
    bow_end_sign: int
    rotated_box: list[float]
    long_axis: list[float]
    long_side: float
    short_side: float
    header_offset_ratio: float | None
    header_axis_angle_deg: float | None
    issue: str | None


@dataclass
class ImageGT:
    """Reference annotations of one image."""

    image_id: str
    split: str
    file_name: str
    width: float
    height: float
    instances: list[InstanceGT] = field(default_factory=list)


# ------------------------------------------------------------------------ parsing
def _text(element: ET.Element, tag: str) -> str | None:
    node = element.find(tag)
    if node is None or node.text is None:
        return None
    return node.text.strip()


def _number(element: ET.Element, tag: str) -> float | None:
    raw = _text(element, tag)
    if raw is None or raw == "":
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_annotation(xml_path: Path) -> tuple[float, float, list[RawObject]]:
    """Parse one HRSC-2016 XML file.

    Returns ``(width, height, objects)``.  Missing numeric fields are kept as
    ``None`` inside :class:`RawObject` so that the caller can classify the
    problem instead of crashing.
    """
    root = ET.parse(xml_path).getroot()
    width = _number(root, "Img_SizeWidth")
    height = _number(root, "Img_SizeHeight")
    objects: list[RawObject] = []
    for node in root.iter("HRSC_Object"):
        cx = _number(node, "mbox_cx")
        cy = _number(node, "mbox_cy")
        w = _number(node, "mbox_w")
        h = _number(node, "mbox_h")
        angle = _number(node, "mbox_ang")
        if None in (cx, cy, w, h, angle):
            raise ValueError(f"{xml_path.name}: incomplete rotated box fields")
        header_x = _number(node, "header_x")
        header_y = _number(node, "header_y")
        present = _text(node, "header_x") is not None and _text(node, "header_y") is not None
        header = (
            (header_x, header_y) if (header_x is not None and header_y is not None) else None
        )
        objects.append(
            RawObject(
                class_id=_text(node, "Class_ID"),
                object_id=_text(node, "Object_ID"),
                cx=cx,
                cy=cy,
                w=w,
                h=h,
                angle=angle,
                header=header,
                header_fields_present=present,
            )
        )
    if width is None or height is None:
        raise ValueError(f"{xml_path.name}: missing Img_SizeWidth/Img_SizeHeight")
    return float(width), float(height), objects


def find_image(images_dir: Path, image_id: str) -> Path | None:
    """Locate the image file for *image_id*, trying the known suffixes."""
    for suffix in IMAGE_SUFFIXES:
        for candidate in (images_dir / f"{image_id}{suffix}", images_dir / f"{image_id}{suffix.upper()}"):
            if candidate.is_file():
                return candidate
    matches = sorted(images_dir.glob(f"{image_id}.*"))
    return matches[0] if matches else None


def image_size(path: Path) -> tuple[int, int] | None:
    """Return ``(width, height)`` via Pillow's header read, or ``None``."""
    try:
        with Image.open(path) as image:
            return int(image.size[0]), int(image.size[1])
    except (OSError, ValueError):
        return None


def load_split_ids(sets_dir: Path, split_files: dict[str, str]) -> dict[str, list[str]]:
    """Read the official image-level split files (``train/val/test``)."""
    splits: dict[str, list[str]] = {}
    for split, file_name in split_files.items():
        path = sets_dir / file_name
        if not path.is_file():
            raise FileNotFoundError(
                f"official split file missing: {path}. "
                "Download the official HRSC-2016 ImageSets/Main and do not re-split the data."
            )
        ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{path} contains duplicated image ids")
        splits[split] = ids
    return splits


def resolve_angle_unit(images: Sequence[RawImage], requested: str, threshold: float) -> str:
    """Decide whether ``mbox_ang`` is in radians or degrees.

    HRSC-2016 stores radians in ``[0, pi/2]``; a few derived releases store
    degrees.  ``auto`` flags the file as degrees when any ``|angle|`` exceeds
    *threshold* (which is larger than pi/2 but smaller than plausible degrees).
    """
    if requested not in {"auto", "rad", "deg"}:
        raise ValueError(f"data.xml.angle_unit must be auto|rad|deg, got {requested!r}")
    if requested != "auto":
        return requested
    largest = max((abs(obj.angle) for image in images for obj in image.objects), default=0.0)
    return "deg" if largest > threshold else "rad"


def to_rotated_box(obj: RawObject, unit: str) -> RotatedBox:
    """Convert a parsed object to :class:`RotatedBox` (angle in radians)."""
    angle = math.radians(obj.angle) if unit == "deg" else obj.angle
    return RotatedBox(obj.cx, obj.cy, obj.w, obj.h, angle)


def hbb_from_rotated(box: RotatedBox, width: float, height: float, min_size: float) -> tuple[list[float], bool]:
    """Axis-aligned hull of the rotated box, clipped to the image.

    Returns ``(x1, y1, x2, y2)`` and whether the box is degenerate (smaller than
    *min_size* on a side or empty after clipping).
    """
    corners = box.corners
    x1, y1 = corners.min(axis=0)
    x2, y2 = corners.max(axis=0)
    x1 = float(np.clip(x1, 0.0, width))
    y1 = float(np.clip(y1, 0.0, height))
    x2 = float(np.clip(x2, 0.0, width))
    y2 = float(np.clip(y2, 0.0, height))
    degenerate = (x2 - x1) < min_size or (y2 - y1) < min_size
    return [x1, y1, x2, y2], bool(degenerate)


def classify_header(
    box: RotatedBox,
    header: tuple[float, float] | None,
    rules: Config,
) -> tuple[int, str | None, float | None, float | None]:
    """Project the head point on the long axis and classify the annotation.

    Returns ``(bow_end_sign, issue, offset_ratio, axis_angle_deg)`` where
    ``bow_end_sign`` is ``+1`` when the head lies on the ``+u`` side of the
    centre, ``-1`` on the ``-u`` side and ``0`` when it cannot be determined.

    ``issue`` is ``None`` for a clean annotation, otherwise the
    :class:`FailureReason` value; an issue never removes the instance.
    """
    if header is None:
        return 0, FailureReason.HEADER_MISSING.value, None, None
    if not (math.isfinite(header[0]) and math.isfinite(header[1])):
        return 0, FailureReason.HEADER_NONFINITE.value, None, None

    axis = box.long_axis
    vector = np.array([header[0] - box.cx, header[1] - box.cy], dtype=float)
    projection = float(np.dot(vector, axis))
    norm = float(np.linalg.norm(vector))
    half_length = max(box.long_side / 2.0, _EPS)

    if box.long_side < float(rules["min_axis_length_px"]):
        return 0, FailureReason.DEGENERATE_ROTATED_BOX.value, projection / half_length, None

    offset_ratio = projection / half_length
    axis_angle = None
    if norm > _EPS:
        cos_angle = float(np.clip(abs(projection) / norm, -1.0, 1.0))
        axis_angle = math.degrees(math.acos(cos_angle))

    if abs(projection) < float(rules["min_header_offset_ratio"]) * half_length:
        return 0, FailureReason.HEADER_NEAR_CENTER.value, offset_ratio, axis_angle
    if axis_angle is not None and axis_angle > float(rules["max_axis_angle_deg"]):
        return 0, FailureReason.HEADER_OFF_AXIS.value, offset_ratio, axis_angle
    return (1 if projection > 0 else -1), None, offset_ratio, axis_angle


# ------------------------------------------------------------------- collection
def collect_images(cfg: Config, report: FailureReport, logger) -> list[RawImage]:
    """Parse every official split and return the annotations in file order."""
    root = resolve(cfg["paths.dataset_root"])
    raw = cfg.section("data.raw")
    images_dir = root / str(raw["images"])
    annotations_dir = root / str(raw["annotations"])
    sets_dir = root / str(raw["image_sets"])
    if not images_dir.is_dir():
        raise FileNotFoundError(f"image directory not found: {images_dir}")
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"annotation directory not found: {annotations_dir}")

    splits = load_split_ids(sets_dir, dict(cfg["data.split_files"]))
    collected: list[RawImage] = []
    seen: dict[str, str] = {}
    for split, ids in splits.items():
        for image_id in ids:
            if image_id in seen:
                report.add("data", FailureReason.SPLIT_MISMATCH, image_id=image_id,
                           detail=f"image in both {seen[image_id]} and {split}")
                continue
            seen[image_id] = split
            xml_path = annotations_dir / f"{image_id}.xml"
            image_path = find_image(images_dir, image_id)
            if not xml_path.is_file():
                report.add("data", FailureReason.XML_MISSING, image_id=image_id, detail=str(xml_path))
                continue
            if image_path is None:
                report.add("data", FailureReason.IMAGE_MISSING, image_id=image_id, detail=str(images_dir))
                continue
            try:
                width, height, objects = parse_annotation(xml_path)
            except (ET.ParseError, ValueError) as exc:
                report.add("data", FailureReason.XML_PARSE_ERROR, image_id=image_id, detail=str(exc))
                continue
            if not objects:
                report.add("data", FailureReason.OBJECTS_EMPTY, image_id=image_id)
            collected.append(
                RawImage(image_id, split, xml_path, image_path, width, height, objects)
            )

    logger.info("parsed %d annotation files (%d instances)", len(collected),
                sum(len(image.objects) for image in collected))
    return collected


def build_gt(
    cfg: Config,
    images: Sequence[RawImage],
    angle_unit: str,
    report: FailureReport,
    logger,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Create the reference annotations and the list of flagged issues."""
    rules = cfg.section("data.gt.issue_rules")
    min_size = float(cfg["data.hbb.min_size_px"])
    clip = bool(cfg["data.hbb.clip_to_image"])

    gt_images: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    split_counts: dict[str, dict[str, int]] = {}
    for image in images:
        instances: list[dict[str, Any]] = []
        for index, obj in enumerate(image.objects):
            instance_id = f"{image.image_id}_{index}"
            box = to_rotated_box(obj, angle_unit)
            bbox, degenerate = hbb_from_rotated(box, image.width, image.height, min_size)
            if not clip:
                corners = box.corners
                bbox = [float(v) for v in (corners.min(axis=0).tolist() + corners.max(axis=0).tolist())]
            if degenerate:
                report.add("data", FailureReason.DEGENERATE_HBB, image_id=image.image_id,
                           instance_id=instance_id, detail=f"bbox={bbox}")

            sign, issue, offset_ratio, axis_angle = classify_header(box, obj.header, rules)
            if issue is not None:
                reason = FailureReason(issue)
                report.add("data", reason, image_id=image.image_id, instance_id=instance_id,
                           detail=f"offset_ratio={offset_ratio} axis_angle_deg={axis_angle}")
                issues.append(
                    {
                        "split": image.split,
                        "image_id": image.image_id,
                        "instance_id": instance_id,
                        "issue": issue,
                        "detail": "",
                        "header_offset_ratio": offset_ratio,
                        "header_axis_angle_deg": axis_angle,
                        "bbox_x1": bbox[0],
                        "bbox_y1": bbox[1],
                        "bbox_x2": bbox[2],
                        "bbox_y2": bbox[3],
                    }
                )

            instances.append(
                {
                    "instance_id": instance_id,
                    "object_id": obj.object_id,
                    "class_id": obj.class_id,
                    "bbox": bbox,
                    "center": [box.cx, box.cy],
                    "header_point": list(obj.header) if obj.header else None,
                    "bow_end_sign": int(sign),
                    "rotated_box": [box.cx, box.cy, box.w, box.h, box.angle_rad],
                    "long_axis": box.long_axis.tolist(),
                    "long_side": box.long_side,
                    "short_side": box.short_side,
                    "header_offset_ratio": offset_ratio,
                    "header_axis_angle_deg": axis_angle,
                    "issue": issue,
                }
            )

        gt_images.append(
            {
                "image_id": image.image_id,
                "split": image.split,
                "file_name": image.image_path.name if image.image_path else f"{image.image_id}.bmp",
                "width": image.width,
                "height": image.height,
                "instances": instances,
            }
        )
        bucket = split_counts.setdefault(image.split, {"images": 0, "instances": 0})
        bucket["images"] += 1
        bucket["instances"] += len(instances)

    logger.info("reference annotations: %s", split_counts)
    gt = {
        "schema_version": 1,
        "dataset": "HRSC2016",
        "angle_unit": angle_unit,
        "bow_sign_convention": (
            "sign of (header_point - rotated_box_center) projected on the rotated-box long axis"
        ),
        "splits": split_counts,
        "images": gt_images,
    }
    return gt, issues


# ----------------------------------------------------------------------- writing
def link_or_copy(source: Path, destination: Path, mode: str, logger) -> None:
    """Create the image in the YOLO tree using *mode* (hardlink/copy/symlink)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    if mode == "hardlink":
        try:
            destination.hardlink_to(source)
            return
        except OSError:
            logger.warning("hardlink failed for %s, falling back to copy", source.name)
    if mode == "symlink":
        try:
            destination.symlink_to(source)
            return
        except OSError:
            logger.warning("symlink failed for %s, falling back to copy", source.name)
    destination.write_bytes(source.read_bytes())


def write_yolo_tree(
    cfg: Config,
    gt: dict[str, Any],
    images: Sequence[RawImage],
    logger,
) -> Path:
    """Write images, YOLO labels and the dataset YAML consumed by YOLOv5."""
    yolo_root = ensure_dir(resolve(cfg["data.yolo.output_dir"]))
    mode = str(cfg["data.yolo.image_mode"])
    overwrite = bool(cfg["data.yolo.overwrite"])
    by_id = {image.image_id: image for image in images}
    class_index = 0  # single class "ship"

    for entry in gt["images"]:
        image = by_id[entry["image_id"]]
        split = entry["split"]
        image_dir = yolo_root / "images" / split
        label_dir = yolo_root / "labels" / split
        ensure_dir(image_dir)
        ensure_dir(label_dir)
        target_image = image_dir / entry["file_name"]
        if overwrite or not target_image.exists():
            link_or_copy(image.image_path, target_image, mode, logger)

        lines = []
        for instance in entry["instances"]:
            width, height = entry["width"], entry["height"]
            x1, y1, x2, y2 = instance["bbox"]
            cx = (x1 + x2) / 2.0 / width
            cy = (y1 + y2) / 2.0 / height
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height
            lines.append(f"{class_index} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (label_dir / f"{entry['image_id']}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                           encoding="utf-8")

    yaml_path = yolo_root / str(cfg["data.yolo.dataset_yaml"])
    import yaml

    content = {
        "path": str(yolo_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(cfg["data.class_names"]),
        "names": {index: name for index, name in enumerate(cfg["data.class_names"])},
    }
    yaml_path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return yaml_path


def check_expected_counts(cfg: Config, gt: dict[str, Any]) -> list[str]:
    """Compare the generated split with the official counts; return problems."""
    expected = cfg.section("data.expected")
    problems: list[str] = []
    for split in expected:
        want = expected[split]
        got = gt["splits"].get(split, {"images": 0, "instances": 0})
        if got["images"] != int(want["images"]) or got["instances"] != int(want["instances"]):
            problems.append(
                f"split {split}: expected {want['images']} images / {want['instances']} instances, "
                f"got {got['images']} / {got['instances']}"
            )
    return problems


# ------------------------------------------------------- README issue statistics
README_BEGIN = "<!-- GT_ISSUES_BEGIN -->"
README_END = "<!-- GT_ISSUES_END -->"
ISSUE_KINDS = (
    FailureReason.HEADER_MISSING.value,
    FailureReason.HEADER_NEAR_CENTER.value,
    FailureReason.HEADER_OFF_AXIS.value,
    FailureReason.DEGENERATE_ROTATED_BOX.value,
)


def render_issues_markdown(gt: dict[str, Any], issues: Sequence[dict[str, Any]]) -> str:
    """Markdown table with the number of flagged instances per split and kind."""
    header = "| split | 实例数 | 异常实例数 | 异常率 | " + " | ".join(ISSUE_KINDS) + " |"
    separator = "|---|---|---|---|" + "---|" * len(ISSUE_KINDS)
    lines = [header, separator]
    for split in ("train", "val", "test"):
        total = int(gt["splits"].get(split, {}).get("instances", 0))
        rows = [row for row in issues if row["split"] == split]
        counts = {kind: 0 for kind in ISSUE_KINDS}
        for row in rows:
            counts[row["issue"]] = counts.get(row["issue"], 0) + 1
        rate = f"{100.0 * len(rows) / total:.2f}%" if total else "—"
        cells = " | ".join(str(counts[kind]) for kind in ISSUE_KINDS)
        lines.append(f"| {split} | {total} | {len(rows)} | {rate} | {cells} |")
    return "\n".join(lines)


def update_readme(readme_path: Path, table: str) -> bool:
    """Replace the marked issue-statistics block of README.md.

    Returns ``False`` when the markers are absent (README edited by hand), in
    which case the caller only logs a warning.
    """
    if not readme_path.is_file():
        return False
    text = readme_path.read_text(encoding="utf-8")
    if README_BEGIN not in text or README_END not in text:
        return False
    start = text.index(README_BEGIN) + len(README_BEGIN)
    end = text.index(README_END)
    replacement = "\n" + table + "\n"
    readme_path.write_text(text[:start] + replacement + text[end:], encoding="utf-8")
    return True


# --------------------------------------------------------------------------- main
def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python data/prepare_hrsc.py [--set a.b=v]``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to the YAML configuration")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="dotted override, e.g. --set data.yolo.overwrite=true")
    parser.add_argument("--run-id", default=None, help="results sub-directory name")
    parser.add_argument("--update-readme", action="store_true",
                        help="write the gt_issues statistics table into README.md")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    set_global_seed(int(cfg["project.seed"]), bool(cfg["project.deterministic"]))
    run_dir = make_run_dir(cfg, "prepare", args.run_id)
    snapshot(cfg, run_dir, sys_argv())
    logger = setup_logger(LOGGER_NAME, run_dir / "prepare.log", cfg["project.log_level"])
    logger.info("run directory: %s", run_dir)
    report = FailureReport(run_dir / str(cfg["logging.failure_report"]))

    images = collect_images(cfg, report, logger)
    angle_unit = resolve_angle_unit(images, str(cfg["data.xml.angle_unit"]),
                                   float(cfg["data.xml.degrees_threshold"]))
    logger.info("mbox_ang interpreted as %s", angle_unit)

    gt, issues = build_gt(cfg, images, angle_unit, report, logger)

    yaml_path = write_yolo_tree(cfg, gt, images, logger)
    gt_dir = ensure_dir(resolve(cfg["data.gt.output_dir"]))
    gt_path = write_json(gt_dir / str(cfg["data.gt.orientations"]), gt)
    issues_path = write_csv(gt_dir / str(cfg["data.gt.issues_csv"]), issues)

    if args.update_readme:
        readme = Path(__file__).resolve().parents[1] / "README.md"
        if update_readme(readme, render_issues_markdown(gt, issues)):
            logger.info("gt_issues table written into %s", readme)
        else:
            logger.warning("could not update %s: markers not found", readme)

    problems = check_expected_counts(cfg, gt)
    if problems:
        for problem in problems:
            logger.error(problem)
        if bool(cfg["data.enforce_expected_counts"]):
            report.save()
            raise SystemExit("official split does not match the expected counts; refusing to continue")

    report.save()
    summary = {
        "run_dir": str(run_dir),
        "yolo_yaml": str(yaml_path),
        "gt_json": str(gt_path),
        "gt_issues_csv": str(issues_path),
        "splits": gt["splits"],
        "n_issues": len(issues),
        "failure_summary": report.summary_line(),
    }
    write_json(run_dir / "prepare_summary.json", summary)
    logger.info("wrote %s", gt_path)
    logger.info("issues: %d (%s)", len(issues), report.summary_line())
    print(json_dumps(summary))
    return 0


def sys_argv() -> list[str]:
    """Return the process argv (kept separate for testability)."""
    import sys

    return list(sys.argv)


def json_dumps(obj: Any) -> str:
    """Compact JSON used for machine-readable stdout."""
    import json

    return json.dumps(obj, indent=2, ensure_ascii=False, default=str)


if __name__ == "__main__":
    raise SystemExit(main())
