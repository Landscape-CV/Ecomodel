from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass
class EcomodelConfig:
    # ── I/O ──────────────────────────────────────────────────────────────────
    input_folder: str = ""
    results_folder: str = "results"
    cylinder_filename: str = "ecomodel_cylinder_data"

    # ── Scalar field mapping ──────────────────────────────────────────────────
    # Which LAS per-point dimension fills the working "intensity" column.
    # Default "intensity"; set to e.g. "Reflectance" for RIEGL-style exports
    # whose standard intensity field is empty.  normalize_scalar rescales the
    # chosen field to 0-65535 so negative/fractional units work with the
    # positive intensity thresholds.
    scalar_field: str = "intensity"
    normalize_scalar: bool = False

    # ── Tile subdivision ─────────────────────────────────────────────────────
    cube_size: float = 10.0
    meter_conversion: float = 1.0

    # ── Ground filtering (CSF) ───────────────────────────────────────────────
    csf_band_size: float = 0.1
    csf_threshold: int = 20
    csf_offset: float = 0.2
    remove_under_ground: bool = True

    # ── Terrain model ────────────────────────────────────────────────────────
    terrain_grid_size: float = 0.1

    # ── Optional cleanup / denoise ───────────────────────────────────────────
    use_denoise: bool = False
    denoise_grid_size: float = 0.1
    denoise_min_points: int = 10
    denoise_resolution: float = 0.05

    # ── Duplicate removal ────────────────────────────────────────────────────
    remove_duplicates: bool = False

    # ── Tree segmentation ────────────────────────────────────────────────────
    segment_intensity_threshold: int = 0
    save_clusters: bool = False

    # ── QSM ──────────────────────────────────────────────────────────────────
    # 0 = no intensity pre-filter (RGI handles leaf removal). A non-zero value
    # discards wood on reflectance-valued scans where wood is not high-intensity.
    qsm_intensity_threshold: int = 0
    save_leaf_removal_output: bool = False
    run_qsm: bool = True
    run_leaf_removal: bool = True

    # ── Visualisation ────────────────────────────────────────────────────────
    create_cylinder_plot: bool = False

    # ── Cover set placeholders ───────────────────────────────────────────────
    # Stored here for GUI/config completeness. These are not yet fully wired
    # through all Ecomodel methods unless explicitly passed downstream.
    patch_diam1: float = 0.15
    ball_rad1: float = 0.15
    nmin1: int = 25
    patch_diam2_min: float = 0.05
    patch_diam2_max: float = 0.08
    ball_rad2: float = 0.09

    # ── RGI placeholders ─────────────────────────────────────────────────────
    # Stored here for GUI/config completeness. These are not yet fully wired
    # into classify_wood_leaf() unless explicitly forwarded by the pipeline.
    rgi_noise_percentile: int = 0
    rgi_angle_deg: float = 7.0
    rgi_curv_thresh: float = 0.07
    rgi_resid_thresh: float = 0.05
    rgi_k: int = 100
    rgi_min_cluster_size: int = 40
    rgi_max_cluster_size: int = 100000
    rgi_smooth_mode: bool = True
    rgi_use_residual_test: bool = True
    rgi_use_curvature_test: bool = True

    # ── Checkpointing ────────────────────────────────────────────────────────
    checkpoint_name: str = "ecomodel_checkpoint"
    checkpoint_folder: str = "pickle"
    use_checkpoint: bool = False
    save_checkpoint: bool = False
    checkpoint_resume_file: str = ""   # full path to .pickle file to resume from

    # ── Pipeline mode ─────────────────────────────────────────────────────────
    pipeline_type: str = "full"        # "full" | "lite"

    # ── Debug mode ────────────────────────────────────────────────────────────
    debug_mode: bool = False  # save intermediates at each step + auto-report

    # ── Lite: general ─────────────────────────────────────────────────────────
    lite_intensity_threshold: int = 0

    # ── Lite: CSF ground removal (different param space from full-pipeline CSF) ──
    lite_csf_cloth_resolution: float = 2.0
    lite_csf_class_threshold: float = 0.5
    lite_csf_iterations: int = 500
    lite_csf_remove_underground: bool = True

    # ── Lite: noise removal ───────────────────────────────────────────────────
    lite_noise_voxel_size: float = 0.25
    lite_noise_min_points: int = 100

    # ── Lite: QSM cover sets (different defaults from full-pipeline cover sets) ─
    lite_patch_diam1: float = 0.025
    lite_ball_rad1: float = 0.03
    lite_nmin1: int = 5
    lite_patch_diam2_min: float = 0.05
    lite_patch_diam2_max: float = 0.08
    lite_ball_rad2: float = 0.09
    # RGI params are shared with the full pipeline (same library, same defaults)

    # ── Lite: instance segmenter ──────────────────────────────────────────────
    lite_segmenter_type: str = "scanline"   # "scanline" | "treelearn"
    treelearn_config_path: str = ""         # path to TreeLearn YAML config
    treelearn_use_gpu: bool = True          # use CUDA; False = CPU (very slow)

    # ── Lite: QSM method ──────────────────────────────────────────────────────
    lite_qsm_method: str = "treeqsm"        # "treeqsm" | "smartqsm"
    smartqsm_dir: str = ""
    smartqsm_python: str = ""
    smartqsm_config: str = ""


# ── Config files (JSON) ───────────────────────────────────────────────────────

CONFIG_FILE_VERSION = 1

# String fields restricted to a fixed set of values.
_CHOICES: dict[str, tuple[str, ...]] = {
    "pipeline_type": ("full", "lite"),
    "lite_segmenter_type": ("scanline", "treelearn"),
    "lite_qsm_method": ("treeqsm", "smartqsm"),
}

def _coerce(name: str, type_name: str, value):
    """Return *value* checked against the field type, or raise ValueError."""
    if type_name == "bool":
        if isinstance(value, bool):
            return value
    elif type_name == "int":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
    elif type_name == "float":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    elif type_name == "str":
        if isinstance(value, str):
            if name in _CHOICES and value not in _CHOICES[name]:
                raise ValueError(
                    f"'{name}' must be one of {', '.join(_CHOICES[name])}; got {value!r}")
            return value
    else:   # unknown annotation - accept as-is
        return value
    raise ValueError(
        f"'{name}' must be {type_name}; got {type(value).__name__} {value!r}")


def config_from_dict(data: dict) -> tuple[EcomodelConfig, list[str]]:
    """Build a config from a dict, returning ``(config, warnings)``."""
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a JSON object at the top level.")

    # Accept a run's metadata.json directly.
    if isinstance(data.get("config_snapshot"), dict):
        data = data["config_snapshot"]

    types = {f.name: f.type for f in fields(EcomodelConfig)}
    values: dict = {}
    warnings: list[str] = []
    for key, value in data.items():
        if key.startswith("_"):
            continue
        if key not in types:
            warnings.append(f"Unknown setting '{key}' ignored.")
            continue
        try:
            values[key] = _coerce(key, types[key], value)
        except ValueError as exc:
            warnings.append(f"{exc} - using default.")
    return EcomodelConfig(**values), warnings


def load_config(path: str | Path) -> tuple[EcomodelConfig, list[str]]:
    """Read a JSON config file.  Raises OSError / ValueError if unreadable."""
    with open(path, encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Not valid JSON: {exc}") from exc
    return config_from_dict(data)


def save_config(config: EcomodelConfig, path: str | Path) -> None:
    """Write *config* to *path* as pretty-printed JSON."""
    data = {"_ecomodel_config_version": CONFIG_FILE_VERSION, **asdict(config)}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
        fh.write("\n")