"""Typed data structures passed between pipeline stages.

Every stage consumes and produces these models. They are Pydantic models so
they validate on construction and serialise cleanly to the cache and to the
JSON report.

Conventions
-----------
* Frame indices are 0-based positions in *decode order of displayed frames*,
  which is exactly the order frames are written back out.
* Times are in seconds, taken from each frame's own presentation timestamp
  (PTS), never from ``index / fps``. This is what keeps variable-frame-rate
  clips correct.
* Pixel coordinates are in the *display* orientation (after applying any
  rotation flag), origin top-left.
* Every measured quantity that may be shown to a user carries a ``confidence``
  in ``[0, 1]``.
"""

from __future__ import annotations

from enum import StrEnum
from fractions import Fraction

from pydantic import BaseModel, ConfigDict, Field, field_serializer


class _Model(BaseModel):
    model_config = ConfigDict(frozen=False, extra="forbid", arbitrary_types_allowed=True)


# --------------------------------------------------------------------------- #
# Stage 0: ingest
# --------------------------------------------------------------------------- #


class AudioStreamInfo(_Model):
    """One audio stream of the input container."""

    index: int
    codec: str
    sample_rate: int | None = None
    channels: int | None = None
    duration_s: float | None = None


class VideoStreamInfo(_Model):
    """The primary video stream of the input container, as ffprobe reports it."""

    index: int
    codec: str
    coded_width: int
    coded_height: int
    rotation_deg: int = Field(0, description="Clockwise display rotation, one of 0/90/180/270.")
    display_width: int
    display_height: int
    time_base: Fraction
    avg_frame_rate: Fraction
    r_frame_rate: Fraction
    pix_fmt: str | None = None
    duration_s: float | None = None
    start_time_s: float = 0.0
    nb_frames_reported: int | None = Field(
        None, description="Container-reported frame count; can be missing or wrong."
    )

    @field_serializer("time_base", "avg_frame_rate", "r_frame_rate")
    def _ser_fraction(self, v: Fraction) -> str:
        return f"{v.numerator}/{v.denominator}"


class ClipInfo(_Model):
    """Metadata of the input clip plus the exact frame timeline we decoded."""

    path: str
    sha256: str
    container: str
    size_bytes: int
    duration_s: float
    video: VideoStreamInfo
    audio: list[AudioStreamInfo] = Field(default_factory=list)
    frame_count: int = Field(..., description="Number of frames actually decoded.")
    frame_pts: list[int] = Field(
        default_factory=list, description="PTS of every decoded frame, in video.time_base units."
    )
    is_vfr: bool = Field(False, description="True when frame intervals vary by more than 10%.")

    @property
    def frame_times_s(self) -> list[float]:
        tb = float(self.video.time_base)
        t0 = self.frame_pts[0] if self.frame_pts else 0
        return [(p - t0) * tb for p in self.frame_pts]

    @property
    def nominal_fps(self) -> float:
        """Average frame rate (frames / duration); use only for display and defaults."""
        fr = self.video.avg_frame_rate
        return float(fr) if fr else 30.0


class SegmentType(StrEnum):
    """Kind of camera view a continuous shot shows."""

    WIDE_GAME = "wide_game"  # broadcast high-angle or All-22: analysable
    TIGHT_GAME = "tight_game"  # close/iso shot of the field: partial analysis at most
    CROWD = "crowd"
    SIDELINE = "sideline"  # bench, coaches, people off the field
    GRAPHIC = "graphic"  # full-screen graphics, slates, wipes
    UNKNOWN = "unknown"


class Capability(StrEnum):
    """Analyses a segment supports. Downstream stages check these before running."""

    TRACKING = "tracking"
    FIELD_MAPPING = "field_mapping"
    SPEED = "speed"  # real-time speed metrics (needs not-slow-motion)


class SegmentFeatures(_Model):
    """Image statistics used to classify a segment (all averaged over sampled frames)."""

    field_ratio: float = Field(..., description="Fraction of pixels in the field-colour range.")
    line_count: float = Field(..., description="Mean count of long bright line segments on the field.")
    edge_density: float = Field(..., description="Mean fraction of Canny edge pixels.")
    texture_energy: float = Field(..., description="Mean high-frequency energy (Laplacian variance, normalised).")
    flat_ratio: float = Field(..., description="Fraction of pixels in large uniform regions (graphics).")
    motion: float = Field(..., description="Median optical-flow magnitude, fraction of frame width per second.")
    dup_ratio: float = Field(..., description="Fraction of consecutive frames that are near-identical.")


class Segment(_Model):
    """A continuous camera shot between two cuts. Tracking IDs reset across segments."""

    index: int
    start_frame: int  # inclusive
    end_frame: int  # exclusive
    start_s: float
    end_s: float
    cut_in: str = Field("start", description="How this segment begins: start, hard_cut or gradual.")
    seg_type: SegmentType = SegmentType.UNKNOWN
    type_confidence: float = 0.0
    type_scores: dict[str, float] = Field(default_factory=dict)
    is_replay: bool = False
    replay_confidence: float = 0.0
    slowmo_score: float = Field(0.0, description="0 = real time, 1 = clearly slowed down.")
    features: SegmentFeatures | None = None
    capabilities: list[Capability] = Field(default_factory=list)

    @property
    def n_frames(self) -> int:
        return self.end_frame - self.start_frame

    def contains(self, frame_idx: int) -> bool:
        return self.start_frame <= frame_idx < self.end_frame


class Rect(_Model):
    x: int
    y: int
    w: int
    h: int


class GraphicsMask(_Model):
    """Static broadcast overlays (score bug, logo, ticker) as rectangles in display pixels."""

    width: int
    height: int
    boxes: list[Rect] = Field(default_factory=list)
    confidence: float = 0.0


class IngestResult(_Model):
    """Everything Stage 0 produces."""

    clip: ClipInfo
    segments: list[Segment]
    graphics: GraphicsMask
    shot_scores: list[float] = Field(
        default_factory=list, description="Per-frame cut score (distance to previous frame)."
    )


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #


class VerificationReport(_Model):
    """Result of comparing the output file to the input with ffprobe."""

    ok: bool
    input_frames: int
    output_frames: int
    input_size: tuple[int, int]
    output_size: tuple[int, int]
    input_duration_s: float
    output_duration_s: float
    pts_max_abs_diff_s: float
    input_audio_streams: int
    output_audio_streams: int
    audio_duration_diff_s: float | None = None
    problems: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Stages 1-3: detection, tracking, teams
# --------------------------------------------------------------------------- #
#
# Per-frame tables (detections, camera motion, track points) are pandas
# DataFrames stored as Parquet; their columns are documented here so every
# stage agrees on them.
#
# detections:   frame, segment, x1, y1, x2, y2, conf, on_field, ref_score,
#               lab_l, lab_a, lab_b, lab_ok, h0..h{N-1} (torso colour histogram)
# motion:       frame, m00, m01, m02, m10, m11, m12, inliers
#               (2x3 affine mapping frame-1 pixel coords to frame pixel coords)
# track_points: segment, track_id, frame, x1, y1, x2, y2, foot_x, foot_y,
#               conf, detected (bool: False when interpolated)


class TrackRole(StrEnum):
    PLAYER = "player"
    REFEREE = "referee"
    OFF_FIELD = "off_field"  # mapped position mostly outside the sidelines (photographers, staff)


class TeamColor(_Model):
    """A team's colour as learned from jerseys in one segment."""

    team: int  # 0 or 1 within the segment (not linked across segments yet)
    lab: tuple[float, float, float]  # median jersey colour, CIE Lab (L 0..100)
    display_rgb: tuple[int, int, int]  # calm display colour derived from `lab`
    n_tracks: int


class TrackSummary(_Model):
    """One tracked person within one segment."""

    track_id: int  # unique within the clip
    segment: int
    start_frame: int
    end_frame: int  # inclusive
    n_detected: int  # frames with a real detection (the rest are interpolated)
    role: TrackRole = TrackRole.PLAYER
    referee_score: float = 0.0
    team: int | None = None
    team_confidence: float = 0.0
    confidence: float = Field(0.0, description="Mean detection confidence x detection coverage.")


class SegmentTracking(_Model):
    segment: int
    camera_motion_confidence: float = 0.0
    teams: list[TeamColor] = Field(default_factory=list)
    teams_confidence: float = 0.0
    n_tracks: int = 0
    note: str = ""


class TrackingResult(_Model):
    """Summary of stages 1-3; per-frame points live in the track_points table."""

    detector: str
    detect_stride: int
    segments: list[SegmentTracking] = Field(default_factory=list)
    tracks: list[TrackSummary] = Field(default_factory=list)


class FieldStatus(StrEnum):
    MAPPED = "mapped"            # most game-view frames have a good registration
    PARTIAL = "partial"          # some frames mapped, the rest screen space
    UNAVAILABLE = "unavailable"  # screen space only


class FieldSegment(_Model):
    """Field registration summary for one segment (Stage 4)."""

    segment: int
    status: FieldStatus = FieldStatus.UNAVAILABLE
    mapped_fraction: float = Field(0.0, description="Share of the segment's frames with a usable homography.")
    mean_quality: float = Field(0.0, description="Mean registration quality (0..1) over mapped frames.")
    keyframes: int = 0
    good_keyframes: int = 0
    median_rms_yd: float | None = Field(None, description="Median reprojection error of fresh fits, yards.")
    x_reference: str = Field(
        "relative",
        description="Field x is relative: x = 0 is the first yard line found in the segment, not a goal line.",
    )
    los_x: float | None = Field(None, description="Line of scrimmage, field x (yards, relative).")
    los_frame: int | None = Field(None, description="Frame the line of scrimmage was measured on (pre-snap).")
    los_confidence: float = 0.0
    offense_team: int | None = Field(None, description="Team id (this segment's) on offense, if determined.")
    play_direction: int = Field(0, description="+1: offense moves towards +x, -1: towards -x, 0: unknown.")
    direction_confidence: float = 0.0
    note: str = ""


class FieldResult(_Model):
    """Stage 4 summary; per-frame homographies live in the field_frames table."""

    length_yd: float
    width_yd: float
    segments: list[FieldSegment] = Field(default_factory=list)


class ScoreboardRead(_Model):
    """What the broadcast score bug said during one camera segment (fields voted over frames).

    A field is None when it wasn't read consistently; ``confidence`` holds vote share x OCR
    confidence per field that was read.
    """

    segment: int
    frames_read: int = 0
    down: int | None = None
    distance: int | None = None  # yards to go; 0 = inches
    goal_to_go: bool | None = None
    quarter: int | None = None  # 5 = overtime
    clock_at_start: str | None = None  # game clock at the first frame read in the segment
    score: tuple[int, int] | None = None  # left team, right team as shown
    yard_line: str | None = None  # e.g. "SEA 35", when the bug shows it
    confidence: dict[str, float] = Field(default_factory=dict)


class ScoreboardResult(_Model):
    reads: list[ScoreboardRead] = Field(default_factory=list)
