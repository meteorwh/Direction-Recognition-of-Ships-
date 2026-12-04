"""Unit tests for ``data/prepare_hrsc.py``.

A miniature HRSC-2016 release is synthesised in ``tmp_path`` (same directory
layout, same XML schema), so the whole conversion runs without the real
dataset.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import pytest
from PIL import Image

from common.config import default_config_path, load_config
from data.prepare_hrsc import (
    RawImage,
    RawObject,
    RotatedBox,
    classify_header,
    hbb_from_rotated,
    main,
    parse_annotation,
    render_issues_markdown,
    resolve_angle_unit,
)

WIDTH, HEIGHT = 100, 80


def _xml(objects: list[dict]) -> str:
    body = "".join(
        f"""
  <HRSC_Object>
    <Class_ID>100000001</Class_ID>
    <Object_ID>{index + 1}</Object_ID>
    <mbox_cx>{obj['cx']}</mbox_cx>
    <mbox_cy>{obj['cy']}</mbox_cy>
    <mbox_w>{obj['w']}</mbox_w>
    <mbox_h>{obj['h']}</mbox_h>
    <mbox_ang>{obj['ang']}</mbox_ang>
    {f'<header_x>{obj["hx"]}</header_x>' if obj.get('hx') is not None else ''}
    {f'<header_y>{obj["hy"]}</header_y>' if obj.get('hy') is not None else ''}
  </HRSC_Object>"""
        for index, obj in enumerate(objects)
    )
    return (
        "<HRSC_Objects>"
        f"<Img_FileName>unused</Img_FileName>"
        f"<Img_SizeWidth>{WIDTH}</Img_SizeWidth>"
        f"<Img_SizeHeight>{HEIGHT}</Img_SizeHeight>"
        f"{body}"
        "</HRSC_Objects>"
    )


@pytest.fixture()
def hrsc_root(tmp_path: Path) -> Path:
    """Create a three-image miniature release with one annotated problem case."""
    root = tmp_path / "HRSC2016"
    (root / "AllImages").mkdir(parents=True)
    (root / "Annotations").mkdir(parents=True)
    (root / "ImageSets" / "Main").mkdir(parents=True)
    for image_id in ("000001", "000002", "000003"):
        Image.new("RGB", (WIDTH, HEIGHT), color=(40, 90, 140)).save(
            root / "AllImages" / f"{image_id}.bmp"
        )
    # train: bow on the +u side, and one instance whose header is missing
    (root / "Annotations" / "000001.xml").write_text(
        _xml(
            [
                {"cx": 50, "cy": 40, "w": 40, "h": 10, "ang": 0.0, "hx": 68, "hy": 40},
                {"cx": 50, "cy": 40, "w": 40, "h": 10, "ang": 0.0, "hx": None, "hy": None},
            ]
        ),
        encoding="utf-8",
    )
    # val: bow on the -u side
    (root / "Annotations" / "000002.xml").write_text(
        _xml([{"cx": 50, "cy": 40, "w": 40, "h": 10, "ang": 0.0, "hx": 32, "hy": 40}]),
        encoding="utf-8",
    )
    # test: degrees annotation, bow along the rotated long axis
    angle_deg = 30.0
    hx = 50 + 18 * math.cos(math.radians(angle_deg))
    hy = 40 + 18 * math.sin(math.radians(angle_deg))
    (root / "Annotations" / "000003.xml").write_text(
        _xml([{"cx": 50, "cy": 40, "w": 40, "h": 10, "ang": angle_deg, "hx": hx, "hy": hy}]),
        encoding="utf-8",
    )
    sets = root / "ImageSets" / "Main"
    (sets / "train.txt").write_text("000001\n", encoding="utf-8")
    (sets / "val.txt").write_text("000002\n", encoding="utf-8")
    (sets / "test.txt").write_text("000003\n", encoding="utf-8")
    return root


def _run_prepare(hrsc_root: Path, tmp_path: Path, *extra: str) -> dict:
    output_root = tmp_path / "runs"
    argv = [
        "--config",
        str(default_config_path()),
        "--set",
        f"paths.dataset_root={hrsc_root.as_posix()}",
        "--set",
        f"data.yolo.output_dir={(tmp_path / 'yolo').as_posix()}",
        "--set",
        f"data.gt.output_dir={(tmp_path / 'gt').as_posix()}",
        "--set",
        f"project.output_root={output_root.as_posix()}",
        "--set",
        "data.enforce_expected_counts=false",
        "--run-id",
        "unit",
        *extra,
    ]
    assert main(argv) == 0
    return json.loads((output_root / "prepare" / "unit" / "prepare_summary.json").read_text("utf-8"))


def test_parse_annotation_reads_box_and_header(hrsc_root: Path) -> None:
    width, height, objects = parse_annotation(hrsc_root / "Annotations" / "000001.xml")
    assert (width, height) == (WIDTH, HEIGHT)
    assert len(objects) == 2
    assert objects[0].header == (68.0, 40.0)
    assert objects[1].header is None
    assert objects[1].header_fields_present is False


def test_hbb_is_axis_aligned_hull(tmp_path: Path) -> None:
    box = RotatedBox(cx=50, cy=40, w=40, h=10, angle_rad=0.0)
    bbox, degenerate = hbb_from_rotated(box, WIDTH, HEIGHT, min_size=2.0)
    assert bbox == pytest.approx([30.0, 35.0, 70.0, 45.0])
    assert degenerate is False


def test_long_axis_follows_longer_side() -> None:
    # h > w: the long side is the one rotated by 90 degrees
    box = RotatedBox(cx=0, cy=0, w=10, h=40, angle_rad=0.0)
    assert box.long_axis == pytest.approx([0.0, 1.0])
    assert box.long_side == 40.0


def test_bow_sign_from_header_projection() -> None:
    rules = load_config().section("data.gt.issue_rules")
    box = RotatedBox(cx=50, cy=40, w=40, h=10, angle_rad=0.0)
    sign, issue, ratio, angle = classify_header(box, (68.0, 40.0), rules)
    assert (sign, issue) == (1, None)
    assert ratio == pytest.approx(0.9)
    assert angle == pytest.approx(0.0, abs=1e-6)

    sign, issue, _, _ = classify_header(box, (32.0, 40.0), rules)
    assert (sign, issue) == (-1, None)


def test_missing_header_is_flagged_not_dropped() -> None:
    rules = load_config().section("data.gt.issue_rules")
    sign, issue, ratio, angle = classify_header(
        RotatedBox(50, 40, 40, 10, 0.0), None, rules
    )
    assert sign == 0
    assert issue == "header_missing"
    assert ratio is None and angle is None


def test_header_near_centre_is_flagged() -> None:
    rules = load_config().section("data.gt.issue_rules")
    sign, issue, ratio, _ = classify_header(RotatedBox(50, 40, 40, 10, 0.0), (51.0, 40.0), rules)
    assert sign == 0
    assert issue == "header_near_center"
    assert ratio is not None and abs(ratio) < 0.25


def test_angle_unit_detection() -> None:
    radians = [
        RawImage("a", "train", Path("a.xml"), None, 10, 10,
                 [RawObject("1", "1", 0, 0, 5, 2, 0.5, None, False)])
    ]
    degrees = [
        RawImage("a", "train", Path("a.xml"), None, 10, 10,
                 [RawObject("1", "1", 0, 0, 5, 2, 30.0, None, False)])
    ]
    assert resolve_angle_unit(radians, "auto", 2.0) == "rad"
    assert resolve_angle_unit(degrees, "auto", 2.0) == "deg"
    assert resolve_angle_unit(degrees, "rad", 2.0) == "rad"


def test_end_to_end_prepare(hrsc_root: Path, tmp_path: Path) -> None:
    summary = _run_prepare(hrsc_root, tmp_path)
    assert summary["splits"] == {
        "train": {"images": 1, "instances": 2},
        "val": {"images": 1, "instances": 1},
        "test": {"images": 1, "instances": 1},
    }

    # YOLO labels: single class 0, normalised, one line per instance
    label = (tmp_path / "yolo" / "labels" / "train" / "000001.txt").read_text("utf-8").splitlines()
    assert len(label) == 2
    cls, cx, cy, bw, bh = label[0].split()
    assert cls == "0"
    assert float(cx) == pytest.approx(0.5, abs=1e-3)
    assert float(bw) == pytest.approx(40 / WIDTH, abs=1e-3)
    assert float(bh) == pytest.approx(10 / HEIGHT, abs=1e-3)

    gt = json.loads((tmp_path / "gt" / "bow_gt.json").read_text("utf-8"))
    instances = {inst["instance_id"]: inst for img in gt["images"] for inst in img["instances"]}
    assert instances["000001_0"]["bow_end_sign"] == 1
    assert instances["000001_1"]["bow_end_sign"] == 0           # kept, not dropped
    assert instances["000001_1"]["issue"] == "header_missing"
    assert instances["000002_0"]["bow_end_sign"] == -1
    assert instances["000003_0"]["bow_end_sign"] == 1           # degrees handled
    assert len(instances) == 4

    issues = list(csv.DictReader((tmp_path / "gt" / "gt_issues.csv").open(encoding="utf-8")))
    assert [row["instance_id"] for row in issues] == ["000001_1"]

    dataset_yaml = (tmp_path / "yolo" / "hrsc2016.yaml").read_text("utf-8")
    assert "nc: 1" in dataset_yaml
    assert "ship" in dataset_yaml
    assert (tmp_path / "yolo" / "images" / "test" / "000003.bmp").exists()


def test_issues_table_renders_counts() -> None:
    gt = {"splits": {"train": {"instances": 2}, "val": {"instances": 1}, "test": {"instances": 1}}}
    issues = [{"split": "train", "issue": "header_missing"}]
    table = render_issues_markdown(gt, issues)
    assert "| train | 2 | 1 | 50.00% | 1 | 0 | 0 | 0 |" in table
    assert "| test | 1 | 0 | 0.00% | 0 | 0 | 0 | 0 |" in table


def test_update_readme_replaces_marked_block(tmp_path: Path) -> None:
    from data.prepare_hrsc import README_BEGIN, README_END, update_readme

    readme = tmp_path / "README.md"
    readme.write_text(f"head\n{README_BEGIN}\nold table\n{README_END}\ntail\n", encoding="utf-8")
    assert update_readme(readme, "| new |") is True
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("head")
    assert "| new |" in text and "old table" not in text
    assert text.rstrip().endswith("tail")


def test_unknown_override_is_rejected() -> None:
    with pytest.raises(Exception):
        load_config(None, ["eval.nonexistent=1"])


if __name__ == "__main__":  # pragma: no cover
    sys.exit(pytest.main([__file__]))
