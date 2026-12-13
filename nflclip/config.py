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


class DetectModeCfg(_Cfg):
    model: str
    imgsz: int
    stride: int


class HelmetCfg(_Cfg):
    enabled: bool
    model: str
    imgsz: int
    conf: float
    min_conf: float
    top_slack: float
    head_zone: float
    body_width_helmets: float
    body_height_helmets: float
    add_lone_helmets: bool
    lone_min_conf: float
    lone_conf_factor: float


class DetectCfg(_Cfg):
    weights_dir: str
    fast: DetectModeCfg
    quality: DetectModeCfg
    conf: float
    iou: float
    batch: int
    max_det: int
    min_box_h_frac: float
    max_box_h_frac: float
    field_close_frac: float
    field_margin_frac: float
    graphics_overlap_max: float
    field_mask_frames: int
    helmets: HelmetCfg

    def mode(self, mode: Mode) -> DetectModeCfg:
        return self.fast if mode == "fast" else self.quality


class RefereeCfg(_Cfg):
    torso_x: tuple[float, float]
    torso_y: tuple[float, float]
    max_saturation: int
    dark_max_value: int
    bright_min_value: int
    achromatic_lo: float
    achromatic_hi: float
    min_dark_frac: float
    min_bright_frac: float
    column_var_lo: float
    column_var_hi: float
    threshold: float


class CameraMotionCfg(_Cfg):
    width: int
    max_corners: int
    quality_level: float
    min_distance: int
    ransac_px: float
    min_inliers: int


class StitchCfg(_Cfg):
    max_gap_s: float
    max_speed_h_per_s: float
    min_appearance_sim: float


class TrackCfg(_Cfg):
    track_high_thresh: float
    track_low_thresh: float
    new_track_thresh: float
    match_thresh: float
    lost_buffer_s: float
    camera_motion: CameraMotionCfg
    stitch: StitchCfg
    interpolate_max_gap_s: float
    smooth_window_s: float
    smooth_polyorder: int
    min_track_s: float


class TeamsCfg(_Cfg):
    samples_per_track: int
    torso_x: tuple[float, float]
    torso_y: tuple[float, float]
    min_pixels: int
    min_tracks: int
    min_confidence: float
    display_sat_min: float
    display_sat_max: float
    display_val_min: float
    display_val_max: float
    min_display_delta_e: float
    jersey_chroma_min: float
    accent_chroma_min: float
    accent_min_frac: float
    light_jersey_l: float
    light_jersey_chroma_max: float
    light_display_rgb: tuple[int, int, int]
    dark_display_rgb: tuple[int, int, int]


class FieldWhiteCfg(_Cfg):
    tophat_px: int
    tophat_min: int
    max_saturation: int


class FieldHoughCfg(_Cfg):
    threshold: int
    min_length_frac: float
    max_gap_px: int


class FieldVpCfg(_Cfg):
    angle_tol_deg: float
    iterations: int
    min_support_segments: int


class FieldHashCfg(_Cfg):
    min_area: int
    max_len_frac: float
    min_elongation: float
    max_blob_frac: float
    min_blob_fill: float
    angle_tol_deg: float
    row_tol_px: float
    row_min_marks: int
    row_iterations: int
    max_rows: int
    min_row_angle_deg: float
    row_match_px: float
    row_merge_px: float


class FieldFitCfg(_Cfg):
    max_line_resid_yd: float
    min_yard_lines: int
    max_gap: int
    snap_tol_yd: float
    lattice_tol_yd: float
    min_lattice_score: float
    min_lattice_marks: int
    label_tol: float
    min_plausibility: float
    hash_pair_prior: float
    min_spacing_ratio: float
    extra_row_mark_bonus: float
    extra_row_max_marks: int
    extra_row_tol_yd: float
    feet_on_field_bonus: float
    missing_row_penalty: float
    missing_row_min_marks: float
    missing_row_frac: float


class FieldQualityCfg(_Cfg):
    good_rms_yd: float
    bad_rms_yd: float
    min_points: int
    full_points: int
    two_row_cap: float
    threshold: float


class FieldTemporalCfg(_Cfg):
    keyframe_every_s: float
    max_hold_s: float
    smooth_s: float
    min_keyframes: int
    outlier_yd: float
    hold_decay: float
    still_hold_s: float
    still_px: float


class FieldOffFieldCfg(_Cfg):
    margin_yd: float
    min_points: int
    min_fraction: float


class FieldCfg(_Cfg):
    length: float
    width: float
    hash_y: tuple[float, float]
    sideline_mark_y: float
    yard_line_spacing: float
    analysis_width: int
    person_pad_frac: float
    mapped_fraction: float
    yard_merge_frac: float
    yard_min_support_frac: float
    off_field: FieldOffFieldCfg
    white: FieldWhiteCfg
    hough: FieldHoughCfg
    vp: FieldVpCfg
    hash: FieldHashCfg
    fit: FieldFitCfg
    quality: FieldQualityCfg
    temporal: FieldTemporalCfg


class ScrimmageCfg(_Cfg):
    speed_window_s: float
    min_players: int
    still_speed: float
    presnap_min_s: float
    snap_speed: float
    snap_within_s: float
    front_quantile: float
    max_neutral_yd: float
    min_confidence: float
    on_line_yd: float
    on_line_margin: float


class ScoreboardCfg(_Cfg):
    enabled: bool
    sample_every_s: float
    min_ocr_conf: float
    min_votes: int
    min_vote_share: float


class PipelineConfig(_Cfg):
    ingest: IngestCfg
    export: ExportCfg
    detect: DetectCfg
    referee: RefereeCfg
    track: TrackCfg
    teams: TeamsCfg
    field: FieldCfg
    scrimmage: ScrimmageCfg
    scoreboard: ScoreboardCfg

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
    line_of_scrimmage: RGBA


class SizesCfg(_Cfg):
    margin: float
    panel_radius: float
    panel_pad_x: float
    panel_pad_y: float
    line_width: float
    marker_max_aspect: float
    font_title: float
    font_body: float
    font_small: float
    line_gap: float


class AnimationCfg(_Cfg):
    fade_frames: int


class FieldDrawCfg(_Cfg):
    width_yd: float
    grid_alpha: float
    marker_radius_yd: float
    referee_radius_yd: float


class MinimapCfg(_Cfg):
    width: float
    pad: float
    window_yd: float
    dot_radius: float
    opacity: float


class ThemeConfig(_Cfg):
    reference_short_side: int
    fonts: FontsCfg
    colors: ColorsCfg
    sizes: SizesCfg
    animation: AnimationCfg
    field: FieldDrawCfg
    minimap: MinimapCfg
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
