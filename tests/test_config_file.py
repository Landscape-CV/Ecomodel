"""
Tests for ``EcomodelConfig`` JSON files and ``EcomodelMainWindow._apply_config``.

Verifies that configurations are preserved across a save/load round trip,
missing or invalid values revert to their defaults with a warning, and
applying a configuration to the main window populates every field.
"""

import json
import os
import sys
from dataclasses import asdict, fields, replace
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).parent.parent))

from gui.config import EcomodelConfig, config_from_dict, load_config, save_config

# Alternate values for the restricted-choice string fields.
_ALT_CHOICES = {
    "pipeline_type": "lite",
    "lite_segmenter_type": "treelearn",
    "lite_qsm_method": "smartqsm",
    "scalar_field": "Reflectance",
}

def _non_default_config() -> EcomodelConfig:
    """Return a config where every field differs from its default."""
    d = EcomodelConfig()
    changes = {}
    for f in fields(EcomodelConfig):
        value = getattr(d, f.name)
        if f.name == "debug_mode":
            continue
        if f.name in _ALT_CHOICES:
            changes[f.name] = _ALT_CHOICES[f.name]
        elif isinstance(value, bool):
            changes[f.name] = not value
        elif isinstance(value, int):
            changes[f.name] = value + 1
        elif isinstance(value, float):
            changes[f.name] = round(value + 0.5, 4)
        elif isinstance(value, str):
            changes[f.name] = f"x_{f.name}"
    return replace(d, **changes)


# ── File-level tests (no GUI) ─────────────────────────────────────────────────

def test_save_load_round_trip(tmp_path):
    cfg = _non_default_config()
    path = tmp_path / "cfg.json"
    save_config(cfg, path)
    loaded, warnings = load_config(path)
    assert warnings == []
    assert loaded == cfg


def test_partial_file_keeps_defaults():
    cfg, warnings = config_from_dict({"cube_size": 25.0, "pipeline_type": "lite"})
    assert warnings == []
    assert cfg == replace(EcomodelConfig(), cube_size=25.0, pipeline_type="lite")


def test_int_accepted_for_float_field():
    cfg, warnings = config_from_dict({"cube_size": 25})
    assert warnings == []
    assert cfg.cube_size == 25.0 and isinstance(cfg.cube_size, float)


def test_invalid_values_warn_and_keep_defaults():
    cfg, warnings = config_from_dict({
        "cube_size": "big",           # wrong type
        "run_qsm": 1,                 # int is not a bool
        "csf_threshold": True,        # bool is not an int
        "pipeline_type": "medium",    # not an allowed choice
        "no_such_setting": 3,         # unknown key
        "_comment": "ignored",        # underscore keys are skipped silently
        "rgi_k": 50,                  # valid - still applied
    })
    assert cfg == replace(EcomodelConfig(), rgi_k=50)
    assert len(warnings) == 5
    joined = "\n".join(warnings)
    for key in ("cube_size", "run_qsm", "csf_threshold", "pipeline_type", "no_such_setting"):
        assert key in joined


def test_accepts_run_metadata_file(tmp_path):
    cfg = _non_default_config()
    meta = {"run_name": "run_1", "cylinder_count": 3, "config_snapshot": asdict(cfg)}
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    loaded, warnings = load_config(path)
    assert warnings == []
    assert loaded == cfg


def test_bad_json_raises(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_non_object_raises():
    with pytest.raises(ValueError):
        config_from_dict([1, 2, 3])


# ── GUI tests ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def window():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from gui.main_window import EcomodelMainWindow

    app = QApplication.instance() or QApplication([])
    win = EcomodelMainWindow()
    yield win
    win.close()


def test_apply_config_round_trips_every_field(window):
    cfg = _non_default_config()
    warnings = window._apply_config(cfg)
    assert warnings == []
    assert window._build_config() == cfg


def test_apply_config_then_defaults(window):
    window._apply_config(_non_default_config())
    assert window._apply_config(EcomodelConfig()) == []
    assert window._build_config() == EcomodelConfig()


def test_apply_config_out_of_range_is_clamped_and_warned(window):
    cfg = replace(EcomodelConfig(), csf_threshold=999999)
    warnings = window._apply_config(cfg)
    assert len(warnings) == 1 and "csf_threshold" in warnings[0]
    assert window._build_config().csf_threshold == window._csf_threshold.maximum()


def test_load_config_file_updates_gui(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: None)

    cfg = _non_default_config()
    path = tmp_path / "cfg.json"
    save_config(cfg, path)
    assert window.load_config_file(str(path)) is True
    assert window._build_config() == cfg

    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert window.load_config_file(str(bad)) is False
    assert window._build_config() == cfg   # unchanged after a failed load
