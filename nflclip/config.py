"""Configuration loading and validation.

All tunable numbers live in YAML files under ``config/``. This module turns them
into validated Pydantic models so a typo fails at start-up, not mid-run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent
CONFIG_DIR = REPO_ROOT / "config"

Mode = Literal["fast", "quality"]


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ----------------------------- pipeline.yaml -------------------------------- #


class ShotsCfg(_Cfg):
    hist_bins: tuple[int, int, int]
    hist_weight: float
    pixel_weight: float
    phase_weight: float
    pixel_gain: float
    coarse_hist_bins: tuple[int, int, int]
    abs_threshold: float
    adaptive_k: float
    window_frames: int
    gradual_window: int
    gradual_threshold: float
    gradual_min_frame_score: float
    gradual_min_span_dist: float
    min_segment_s: float


class ClassifyCfg(_Cfg):
    sample_frames: int
    field_hsv_low: tuple[int, int, int]
    field_hsv_high: tuple[int, int, int]
    field_open_frac: float
    line_max_saturation: int
    line_min_value: int
    hough_min_length_frac: float
    hough_max_gap_frac: float
    hough_threshold: int
    texture_norm: float
    flow_width: int
    flat_block_px: int
    flat_std_max: float
    flat_min_mean: float
    dup_rel: float
    dup_window: int
    dup_ref_quantile: float
    dup_min_motion: float
    wide_min_field_ratio: float
    wide_field_ratio_floor: float
    wide_min_lines: float
    tight_min_field_ratio: float
    graphic_min_flat_ratio: float
    crowd_max_field_ratio: float
    crowd_min_texture: float
    min_type_confidence: float


class SlowmoCfg(_Cfg):
    wide_motion_slow: float
    wide_motion_normal: float
    dup_ratio_ignore: float
    dup_ratio_slow: float
    disable_speed_above: float


class ReplayCfg(_Cfg):
    slowmo_weight: float
    wipe_neighbour_weight: float
    gradual_cut_weight: float
    threshold: float


class GraphicsMaskCfg(_Cfg):
    sample_frames: int
    static_std_max: float
    edge_persistence_min: float
    border_band_frac: float
    min_area_frac: float
    max_area_frac: float
    min_scene_motion: float
    pad_px_frac: float
    min_gradient_balance: float


class IngestCfg(_Cfg):
    analysis_width: int
    shots: ShotsCfg
    classify: ClassifyCfg
    slowmo: SlowmoCfg
    replay: ReplayCfg
    graphics_mask: GraphicsMaskCfg


class ExportCfg(_Cfg):
    video_codec: str
    pix_fmt: str
    crf_quality: int
    crf_fast: int
    preset_quality: str
    preset_fast: str
    mp4_copy_audio_codecs: tuple[str, ...]
    fallback_audio_codec: str
    fallback_audio_bitrate: str
    max_pts_diff_frames: float
    max_audio_duration_diff_s: float


class ModeCfg(_Cfg):
    detect_stride: int


class PipelineConfig(_Cfg):
    ingest: IngestCfg
    export: ExportCfg
    modes: dict[str, ModeCfg]

    def fingerprint(self, *sections: str) -> str:
        """Short hash of the given config sections, used as part of cache keys."""
        data = self.model_dump(mode="json")
        sub = {s: data[s] for s in sections} if sections else data
        blob = json.dumps(sub, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]


# ------------------------------- theme.yaml --------------------------------- #


class FontsCfg(_Cfg):
    regular: str
    medium: str
    semibold: str


RGBA = tuple[int, int, int, int]


class ColorsCfg(_Cfg):
    panel_bg: RGBA
    panel_border: RGBA
    text_primary: RGBA
    text_secondary: RGBA
    accent: RGBA
    good: RGBA
    bad: RGBA
    graphics_mask: RGBA


class SizesCfg(_Cfg):
    margin: float
    panel_radius: float
    panel_pad_x: float
    panel_pad_y: float
    line_width: float
    font_title: float
    font_body: float
    font_small: float
    line_gap: float


class AnimationCfg(_Cfg):
    fade_frames: int


class ThemeConfig(_Cfg):
    reference_short_side: int
    fonts: FontsCfg
    colors: ColorsCfg
    sizes: SizesCfg
    animation: AnimationCfg
    elements: dict[str, bool]

    def font_path(self, weight: Literal["regular", "medium", "semibold"]) -> Path:
        p = Path(getattr(self.fonts, weight))
        return p if p.is_absolute() else REPO_ROOT / p


# -------------------------------- loading ----------------------------------- #


def _read_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_pipeline_config(path: Path | None = None) -> PipelineConfig:
    return PipelineConfig.model_validate(_read_yaml(path or CONFIG_DIR / "pipeline.yaml"))


def load_theme_config(path: Path | None = None) -> ThemeConfig:
    return ThemeConfig.model_validate(_read_yaml(path or CONFIG_DIR / "theme.yaml"))
