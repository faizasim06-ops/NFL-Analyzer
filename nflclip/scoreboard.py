"""Read the broadcast score bug: down, distance, quarter, clock, score and (when shown) yard line.

Stage 0 already knows where the score bug is (the static graphics mask). Here a few
frames per camera segment are cropped to those boxes and read with RapidOCR (ONNX,
small, CPU). Text is parsed with plain patterns; each field is voted over the frames of
the segment and reported with a confidence (vote share x OCR confidence). Nothing is
guessed: a field that isn't read consistently is left out.

The down and distance give each play its context ("3rd & 3"). With the line of
scrimmage and the ball carrier's end position from tracking, later milestones turn that
into "needed 3, gained 7".
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict

import numpy as np

from nflclip.config import ScoreboardCfg
from nflclip.ingest.frames import iter_frames
from nflclip.models import IngestResult, ScoreboardRead, SegmentType

log = logging.getLogger(__name__)

DOWN_RE = re.compile(r"\b([1-4])\s*(?:ST|ND|RD|TH)\s*&\s*(GOAL|GL|INCHES|IN|\d{1,2})\b", re.I)
QUARTER_RE = re.compile(r"^(1ST|2ND|3RD|4TH|OT|1|2|3|4)$", re.I)
CLOCK_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
SCORE_RE = re.compile(r"^\d{1,2}$")
YARD_RE = re.compile(r"\b(OWN|OPP|[A-Z]{2,3})\s+(\d{1,2})\b")
QUARTER_NUM = {"1ST": 1, "2ND": 2, "3RD": 3, "4TH": 4, "OT": 5, "1": 1, "2": 2, "3": 3, "4": 4}


def _ocr_engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        return None
    return RapidOCR()


def parse_tokens(tokens: list[tuple[str, float, float, float]]) -> dict[str, tuple[object, float]]:
    """Fields read from one frame's OCR tokens (text, conf, x, y), each with the token's confidence."""
    out: dict[str, tuple[object, float]] = {}
    joined = " ".join(t for t, *_ in tokens)
    m = DOWN_RE.search(joined.replace("&", " & "))
    if m:
        conf = min(c for t, c, *_ in tokens if m.group(1) in t or "&" in t)
        dist = m.group(2).upper()
        out["down"] = (int(m.group(1)), conf)
        out["goal_to_go"] = (dist in ("GOAL", "GL"), conf)
        if dist.isdigit():
            out["distance"] = (int(dist), conf)
        elif dist in ("INCHES", "IN"):
            out["distance"] = (0, conf)
    for t, c, _x, _y in tokens:
        u = t.upper().replace(" ", "")
        if "quarter" not in out and QUARTER_RE.match(u) and not u.isdigit():
            out["quarter"] = (QUARTER_NUM[u], c)
        cm = CLOCK_RE.match(u)
        if cm and "clock" not in out and int(cm.group(2)) < 60 and int(cm.group(1)) <= 15:
            out["clock"] = (f"{int(cm.group(1))}:{cm.group(2)}", c)
    # Scores: the two largest-font standalone numbers would need box heights; use the two
    # numbers on the top text line of the bug that aren't the down, clock or play clock.
    if tokens:
        top = min(y for *_, y in tokens)
        span = max(y for *_, y in tokens) - top
        nums = sorted([(x, int(t), c) for t, c, x, y in tokens if SCORE_RE.match(t) and y - top < 0.45 * span])
        if len(nums) == 2:
            out["score"] = ((nums[0][1], nums[1][1]), min(nums[0][2], nums[1][2]))
    ym = YARD_RE.search(joined.upper())
    if ym and ym.group(1) not in ("ST", "ND", "RD", "TH") and 1 <= int(ym.group(2)) <= 50:
        out["yard_line"] = (f"{ym.group(1)} {int(ym.group(2))}", 0.0)
    return out


def read_scoreboard(ingest: IngestResult, cfg: ScoreboardCfg) -> list[ScoreboardRead]:
    """One read per game segment (fields voted over sampled frames). Empty if OCR is unavailable."""
    boxes = ingest.graphics.boxes
    if not cfg.enabled or not boxes:
        return []
    engine = _ocr_engine()
    if engine is None:
        log.info("rapidocr-onnxruntime not installed; scoreboard reading skipped")
        return []
    clip = ingest.clip
    H = clip.video.display_height
    # The score bug: graphics boxes in the bottom band (else the top band), read as one crop.
    band = [b for b in boxes if b.y > H * 0.6] or [b for b in boxes if b.y + b.h < H * 0.4]
    if not band:
        return []
    x0, y0 = min(b.x for b in band), min(b.y for b in band)
    x1, y1 = max(b.x + b.w for b in band), max(b.y + b.h for b in band)
    times = clip.frame_times_s
    want: dict[int, int] = {}
    for s in ingest.segments:
        if s.seg_type not in (SegmentType.WIDE_GAME, SegmentType.TIGHT_GAME) or s.is_replay:
            continue
        step = max(1, round(cfg.sample_every_s / max(1e-6, times[1] - times[0])))
        for f in range(s.start_frame + step // 2, s.end_frame, step):
            want[f] = s.index
    votes: dict[int, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    confs: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    n_frames: Counter = Counter()
    first_clock: dict[int, tuple[str, float]] = {}
    for fr in iter_frames(clip.path, clip.video.index, clip.video.rotation_deg):
        seg = want.get(fr.index)
        if seg is None:
            continue
        crop = fr.image[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        result, _ = engine(crop)
        tokens = [(t, float(c), float(np.mean([p[0] for p in b])), float(np.mean([p[1] for p in b])))
                  for b, t, c in (result or []) if float(c) >= cfg.min_ocr_conf]
        n_frames[seg] += 1
        for k, (v, c) in parse_tokens(tokens).items():
            if k == "clock":  # the game clock runs: keep the first read of the segment
                first_clock.setdefault(seg, (v, c))
                continue
            votes[seg][k][v] += 1
            confs[seg][k].append(c)
    reads = []
    for seg in set(votes) | set(first_clock):
        fields = votes.get(seg, {})
        r = ScoreboardRead(segment=seg, frames_read=n_frames[seg])
        if seg in first_clock:
            r.clock_at_start, r.confidence["clock_at_start"] = first_clock[seg][0], round(first_clock[seg][1], 2)
        for k, cnt in fields.items():
            v, n = cnt.most_common(1)[0]
            share = n / max(1, n_frames[seg])
            if share < cfg.min_vote_share or n < cfg.min_votes:
                continue
            conf = round(share * float(np.median(confs[seg][k] or [0.0])), 2) if k != "yard_line" else round(share, 2)
            setattr(r, k, v)
            r.confidence[k] = conf
        reads.append(r)
    reads.sort(key=lambda r: r.segment)
    return reads
