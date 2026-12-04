"""Unit tests for the YOLOv5 command construction (no torch required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from common.config import load_config
from detect.train_yolo import AUGMENT_KEYS, HYP_KEYS, build_hyp, build_train_command, load_base_hyp


def test_hyp_contains_every_configured_value() -> None:
    cfg = load_config()
    hyp = build_hyp(cfg, load_base_hyp(cfg))
    for key in HYP_KEYS:
        assert hyp[key] == pytest.approx(float(cfg[f"detect.train.{key}"]))
    for key in AUGMENT_KEYS:
        assert hyp[key] == pytest.approx(float(cfg[f"detect.train.augment.{key}"]))
    # loss weights are inherited untouched from the shipped YOLOv5 hypothesis
    assert hyp["box"] == pytest.approx(0.05)
    assert hyp["anchor_t"] == pytest.approx(4.0)


def test_paper_learning_rate_schedule_is_preserved() -> None:
    cfg = load_config()
    hyp = build_hyp(cfg, load_base_hyp(cfg))
    assert hyp["lr0"] == pytest.approx(0.01)
    assert hyp["lrf"] == pytest.approx(0.1)          # 0.01 -> 0.001
    assert hyp["momentum"] == pytest.approx(0.937)
    assert hyp["weight_decay"] == pytest.approx(0.0005)


def test_augmentation_matches_the_paper() -> None:
    cfg = load_config()
    hyp = build_hyp(cfg, load_base_hyp(cfg))
    assert hyp["mosaic"] == pytest.approx(1.0)
    assert hyp["scale"] == pytest.approx(0.5)
    assert hyp["fliplr"] == pytest.approx(0.5)
    assert hyp["flipud"] == pytest.approx(0.0)
    assert hyp["hsv_h"] == pytest.approx(0.0)
    assert hyp["degrees"] == pytest.approx(0.0)


def test_train_command_contains_all_required_flags(tmp_path: Path) -> None:
    weights = tmp_path / "yolov5s.pt"
    weights.write_bytes(b"stub")
    cfg = load_config(None, [f"detect.coco_weights.s={weights.as_posix()}"])
    command = build_train_command(
        cfg,
        backbone="s",
        seed=2,
        data_yaml=tmp_path / "data.yaml",
        hyp_path=tmp_path / "hyp.yaml",
        project_dir=tmp_path / "runs",
        name="s_seed2",
    )
    assert "--batch-size" in command and command[command.index("--batch-size") + 1] == "2"
    assert command[command.index("--epochs") + 1] == "200"
    assert command[command.index("--imgsz") + 1] == "640"
    assert command[command.index("--optimizer") + 1] == "SGD"
    assert command[command.index("--seed") + 1] == "2"
    assert "--cos-lr" in command
    assert command[command.index("--cfg") + 1] == "models/yolov5s.yaml"
    assert command[command.index("--weights") + 1] == str(weights)
    assert command[command.index("--name") + 1] == "s_seed2"


def test_unknown_backbone_is_rejected(tmp_path: Path) -> None:
    cfg = load_config()
    with pytest.raises(ValueError):
        build_train_command(
            cfg, backbone="x", seed=0, data_yaml=tmp_path / "d.yaml",
            hyp_path=tmp_path / "h.yaml", project_dir=tmp_path, name="x",
        )


def test_missing_coco_weights_is_an_explicit_error(tmp_path: Path) -> None:
    cfg = load_config(None, [f"detect.coco_weights.s={(tmp_path / 'missing.pt').as_posix()}"])
    with pytest.raises(FileNotFoundError):
        build_train_command(
            cfg, backbone="s", seed=0, data_yaml=tmp_path / "d.yaml",
            hyp_path=tmp_path / "h.yaml", project_dir=tmp_path, name="s_seed0",
        )
