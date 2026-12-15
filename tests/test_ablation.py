"""Tests for the revised Table 3 (outputs + throughput, no chance accuracy)."""

from __future__ import annotations

import pytest

from common.config import load_config
from eval.ablation import build_table


def test_table3_mirrors_revised_manuscript_columns() -> None:
    cfg = load_config()
    rows = build_table(cfg, {"baseline": 67.6, "model_a": 42.1, "model_b": 40.1})
    assert [row["Configuration"] for row in rows] == ["Baseline", "Model A", "Model B"]
    assert rows[0]["Processing included"] == "YOLOv5s detection"
    assert rows[0]["Output"] == "Horizontal box"
    assert rows[1]["Output"] == "Candidate region"
    assert rows[2]["Output"] == "Predicted bow end"
    # the chance-accuracy column was removed by the major revision
    assert all("Orientation Acc. (%)" not in row for row in rows)
    assert rows[0]["FPS"] == pytest.approx(67.6)
    assert rows[0]["ms/frame"] == pytest.approx(14.79, abs=0.01)
    assert rows[1]["ms/frame"] == pytest.approx(23.75, abs=0.01)
    assert rows[2]["ms/frame"] == pytest.approx(24.94, abs=0.01)


def test_table3_handles_missing_fps() -> None:
    cfg = load_config()
    rows = build_table(cfg, {})
    assert all(row["FPS"] is None and row["ms/frame"] is None for row in rows)
