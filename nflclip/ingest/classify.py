"""Segment classification, slow-motion and replay detection.

This is a transparent, rule-based classifier over image statistics. Each view
type gets a soft score in ``[0, 1]`` from simple, documented formulas; the
highest score wins if it is confident enough, otherwise the segment is
``unknown`` and passes through untouched (the honest default).

``field_ratio`` counts only *contiguous* field-coloured surface (the mask is
morphologically opened), so green clothing in a crowd doesn't look like grass.

Formulas (``r`` = ramp, a clipped linear map to [0, 1]):

* wide game  = r(field_ratio; wide_floor → wide_min) · r(lines; 0 → wide_min_lines)
* tight game = r(field_ratio; crowd_max → tight_min) · (1 − r(lines; 0 → wide_min_lines))
* graphic    = r(flat_ratio; 0.5*graphic_min → graphic_min) · (1 − r(field_ratio; 0 → tight_min))
* crowd      = (1 − r(field_ratio; crowd_max → 2*crowd_max)) · r(texture; 0.5*crowd_min → crowd_min)
               · (1 − flat) · (1 − r(lines; 0 → wide_min_lines))
* sideline   = r(field_ratio; crowd_max → tight_min) · (1 − r(field_ratio; tight_min → wide_min))
               · r(texture; 0.5*crowd_min → crowd_min) · (1 − r(lines; 0 → wide_min_lines))

Without a person detector (Milestone 2) "sideline" and "tight game" are hard to
tell apart; both are excluded from full analytics in Milestone 1, so the
confusion costs nothing yet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from nflclip.config import ClassifyCfg, ReplayCfg, SlowmoCfg
from nflclip.models import Capability, Segment, SegmentFeatures, SegmentType


def ramp(x: float, lo: float, hi: float) -> float:
    """0 at ``lo``, 1 at ``hi``, linear in between, clipped."""
    if hi == lo:
        return float(x >= hi)
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def duplicate_ratio(frame_diff: np.ndarray, c: ClassifyCfg) -> float:
    """Fraction of frames that repeat the previous one while the scene is otherwise moving.

    Frame-repeat slow motion shows an alternating pattern (near-zero difference,
    then a normal one). Comparing each difference with the *local median*
    makes a constant slow pan (all differences small but similar) not count.
    """
    d = np.asarray(frame_diff, dtype=np.float64)
    if len(d) < 3:
        return 0.0
    ref = pd.Series(d).rolling(c.dup_window, center=True, min_periods=1).quantile(c.dup_ref_quantile).to_numpy()
    moving = ref > c.dup_min_motion
    if not moving.any():
        return 0.0
    dup = (d < c.dup_rel * ref) & moving
    return float(dup.sum() / moving.sum())


def segment_features(df: pd.DataFrame, start: int, end: int, c: ClassifyCfg) -> SegmentFeatures:
    """Average the per-frame features of frames ``[start, end)``.

    View statistics are averaged over ``n_samples`` evenly spaced frames (they
    change slowly); motion and duplicates use every frame (they are per-pair).
    """
    seg = df.iloc[start:end]
    idx = np.unique(np.linspace(0, len(seg) - 1, num=min(c.sample_frames, len(seg))).round().astype(int))
    sample = seg.iloc[idx]
    pairs = seg.iloc[1:]  # first frame's motion is relative to the previous segment
    motion = pairs["motion"].dropna()
    return SegmentFeatures(
        field_ratio=float(sample["field_ratio"].mean()),
        line_count=float(sample["line_count"].mean()),
        edge_density=float(sample["edge_density"].mean()),
        texture_energy=float(sample["texture"].mean()),
        flat_ratio=float(sample["flat_ratio"].mean()),
        motion=float(motion.median()) if len(motion) else 0.0,
        dup_ratio=duplicate_ratio(pairs["frame_diff"].to_numpy(), c),
    )


def type_scores(f: SegmentFeatures, c: ClassifyCfg) -> dict[str, float]:
    lines = ramp(f.line_count, 0.0, c.wide_min_lines)
    tex = ramp(f.texture_energy, 0.5 * c.crowd_min_texture, c.crowd_min_texture)
    flat = ramp(f.flat_ratio, 0.5 * c.graphic_min_flat_ratio, c.graphic_min_flat_ratio)
    return {
        SegmentType.WIDE_GAME.value: ramp(f.field_ratio, c.wide_field_ratio_floor, c.wide_min_field_ratio) * lines,
        SegmentType.TIGHT_GAME.value: ramp(f.field_ratio, c.crowd_max_field_ratio, c.tight_min_field_ratio)
        * (1 - lines),
        SegmentType.GRAPHIC.value: flat * (1 - ramp(f.field_ratio, 0.0, c.tight_min_field_ratio)),
        SegmentType.CROWD.value: (1 - ramp(f.field_ratio, c.crowd_max_field_ratio, 2 * c.crowd_max_field_ratio))
        * tex * (1 - flat) * (1 - lines),
        SegmentType.SIDELINE.value: ramp(f.field_ratio, c.crowd_max_field_ratio, c.tight_min_field_ratio)
        * (1 - ramp(f.field_ratio, c.tight_min_field_ratio, c.wide_min_field_ratio))
        * tex * (1 - lines),
    }


def pick_type(scores: dict[str, float], min_conf: float) -> tuple[SegmentType, float]:
    """Highest score wins; confidence is discounted when the runner-up is close."""
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    (best, s1), (_, s2) = ranked[0], ranked[1]
    conf = s1 * (1.0 - 0.5 * (s2 / s1)) if s1 > 0 else 0.0
    if conf < min_conf:
        return SegmentType.UNKNOWN, conf
    return SegmentType(best), conf


def slowmo_score(f: SegmentFeatures, seg_type: SegmentType, c: SlowmoCfg) -> float:
    """0 = real time, 1 = clearly slowed down.

    Two cues: repeated frames (frame-doubling slow motion) and unusually low
    motion for a game view. Low motion alone is weak evidence (players are
    still before the snap), so it can at most reach 0.5 on its own.
    """
    dup = ramp(f.dup_ratio, c.dup_ratio_ignore, c.dup_ratio_slow)
    if seg_type in (SegmentType.WIDE_GAME, SegmentType.TIGHT_GAME):
        slow = 1.0 - ramp(f.motion, c.wide_motion_slow, c.wide_motion_normal)
    else:
        slow = 0.0
    return float(max(dup, 0.5 * slow))


def classify_segments(
    segments: list[Segment],
    df: pd.DataFrame,
    cls_cfg: ClassifyCfg,
    slow_cfg: SlowmoCfg,
    replay_cfg: ReplayCfg,
) -> list[Segment]:
    """Fill in type, slow-motion, replay and capabilities for each segment (in place)."""
    for seg in segments:
        f = segment_features(df, seg.start_frame, seg.end_frame, cls_cfg)
        seg.features = f
        seg.type_scores = {k: round(v, 3) for k, v in type_scores(f, cls_cfg).items()}
        seg.seg_type, seg.type_confidence = pick_type(seg.type_scores, cls_cfg.min_type_confidence)
        seg.slowmo_score = slowmo_score(f, seg.seg_type, slow_cfg)

    # Replays need the neighbours' types, so they are a second pass.
    for i, seg in enumerate(segments):
        if seg.seg_type not in (SegmentType.WIDE_GAME, SegmentType.TIGHT_GAME):
            continue
        prev_seg = segments[i - 1] if i > 0 else None
        next_seg = segments[i + 1] if i + 1 < len(segments) else None
        wipe = any(
            s is not None and s.seg_type == SegmentType.GRAPHIC and (s.end_s - s.start_s) < 1.5
            for s in (prev_seg, next_seg)
        )
        gradual = seg.cut_in == "gradual" or (next_seg is not None and next_seg.cut_in == "gradual")
        score = (
            replay_cfg.slowmo_weight * seg.slowmo_score
            + replay_cfg.wipe_neighbour_weight * wipe
            + replay_cfg.gradual_cut_weight * gradual
        )
        seg.replay_confidence = round(min(1.0, score), 3)
        seg.is_replay = seg.replay_confidence >= replay_cfg.threshold
        if seg.is_replay:
            seg.slowmo_score = max(seg.slowmo_score, seg.replay_confidence)

    for seg in segments:
        caps: list[Capability] = []
        if not seg.is_replay:
            if seg.seg_type == SegmentType.WIDE_GAME:
                caps = [Capability.TRACKING, Capability.FIELD_MAPPING]
            elif seg.seg_type == SegmentType.TIGHT_GAME:
                caps = [Capability.TRACKING]
            if caps and seg.slowmo_score <= slow_cfg.disable_speed_above:
                caps.append(Capability.SPEED)
        seg.capabilities = caps
    return segments
