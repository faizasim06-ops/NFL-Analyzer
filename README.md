# NFL Clip Analyzer

Give it any NFL game clip (broadcast, All-22 coaches film, a phone video or a social media highlight) and it returns
**the same clip, frame for frame**, with a calm, professional analytical overlay: tracked players and ball, field
mapping, metrics, and transparent grades. Every number on screen comes from measured tracking data and carries a
confidence score; when the data can't support a number, the overlay says so instead of guessing.

> **Status: Milestone 1 of 9 complete.** Video round trip with exact timing, camera-cut detection, segment
> classification (game view, close-up, crowd, graphic, replay), slow-motion scoring and the broadcast-graphics mask.
> Detection and tracking arrive in Milestone 2. See [Roadmap](#roadmap).

## Installation

Requirements: Python 3.11, ffmpeg (with ffprobe), macOS, Linux or Windows.

```bash
# macOS
brew install python@3.11 ffmpeg
git clone https://github.com/faizasim06-ops/nfl-analyzer.git
cd nfl-analyzer
make setup          # creates .venv and installs pinned dependencies (requirements.txt)
make test           # 22 tests, about 10 seconds
```

Hardware is detected automatically (CUDA, Apple Metal/MPS, or CPU). From Milestone 2 the detection models need
PyTorch: `make setup-ml`.

## Usage

```bash
.venv/bin/python -m nflclip analyze input.mp4 -o output.mp4
```

Writes `output.mp4` (the annotated clip) and `output_report.json`. Useful options:

| Option | Effect |
| --- | --- |
| `--fast` / `--quality` | Speed versus accuracy (default: quality on CUDA, fast otherwise) |
| `--device cuda\|mps\|cpu` | Override hardware detection |
| `--no-cache` | Recompute every stage (otherwise reused from `.cache/`) |
| `--no-debug-segments`, `--no-status-tag`, `--no-graphics-mask-outline` | Hide individual overlay elements |
| `-v` | Log each stage's decisions |

`python -m nflclip probe clip.mp4` prints the clip's metadata and detected segments as JSON without rendering.

## How the output stays identical to the input

* Frames are decoded with PyAV, which exposes every frame's presentation timestamp (PTS). The encoder writes each
  rendered frame with **the same PTS in the same time base**, so variable-frame-rate clips keep their exact timing
  rather than being resampled to a constant rate.
* Rotation flags (phone video) are applied when decoding, so the overlay is drawn upright; the output is written in
  display orientation with no flag. A test checks our frames are pixel-identical to ffmpeg's own auto-rotation.
* The original audio is stream-copied (bit-exact) with `ffmpeg -copyts`, preserving the audio/video offset. Codecs
  that MP4 can't hold (for example Vorbis) are re-encoded to AAC 192 kbit/s.
* After writing, `ffprobe` verifies frame count, resolution, every frame timestamp (within half a frame), audio stream
  count, audio duration and audio/video offset. Any mismatch fails the run with exit code 2 (the report is still
  written for debugging).
* Odd frame sizes can't use 4:2:0 chroma, so they are encoded as yuv444p rather than padded or cropped.

## Architecture

```
nflclip/
  models.py        typed data passed between stages (Pydantic): ClipInfo, Segment, GraphicsMask, ...
  config.py        loads and validates config/*.yaml
  pipeline.py      orchestrator: stages in order, per-stage cache, failure policy
  cli.py           command-line interface with per-stage progress and ETA
  ingest/          Stage 0: probe, frame decoding, per-frame features, shots, classification, graphics mask
  render/          drawing primitives (resolution scaling, anti-aliasing, panels) and overlays
  export/          encoder with exact PTS, audio remux, ffprobe verification
  utils/           hashing, cache, hardware detection
  detect/ track/ teams/ field/ ball/ pose/ presnap/ qb_vision/ metrics/ grading/   (later milestones)
config/            pipeline.yaml (every threshold), theme.yaml (overlay look and toggles), grading.yaml (later)
scripts/           synthetic test-clip generator; dataset, fine-tuning and evaluation scripts (later)
tests/             pytest: unit tests for the maths, end-to-end round trips on generated clips
assets/fonts/      Inter (SIL Open Font License)
```

**Caching.** Each stage's output is stored in `.cache/<clip-sha256>/<stage>-<config-hash>.json|parquet`. The key
includes a hash of the config sections that stage depends on, so changing the theme reruns only rendering.

**Failure policy.** Analysis stages degrade gracefully: on an error or low confidence the feature is switched off for
that segment and the overlay says so. Export never degrades: timing and audio must match or the run fails.

## Stage 0: how each decision is made

All thresholds live in `config/pipeline.yaml` with comments. Statistics are computed on frames downscaled to 320 px
wide in a single decoding pass, so memory use doesn't grow with clip length.

| Output | Method |
| --- | --- |
| **Camera cuts** | Per-frame cut score = 0.45 × colour-histogram distance + 0.15 × thumbnail difference + 0.40 × (1 − phase-correlation peak). A continuous shot, even a fast pan, is a shifted copy of the previous frame and correlates strongly; a cut doesn't, even between two shots of the same green field. A frame is a cut when its score exceeds 0.30 **and** the local median + 6 × MAD. Dissolves and wipes are found as windows with a high summed score whose end frames look different. Segments shorter than 0.4 s are merged. |
| **View type** | Rule-based scores from contiguous field-colour area, count of long bright lines on the field (yard lines), texture, and large flat regions. Wide game view needs field area and yard lines; close-up has field but no lines; crowd has texture and little field; graphic has large flat, non-dark regions. Below 0.35 confidence the segment is "unclassified" and passes through untouched. |
| **Slow motion** | Two cues: repeated frames (a frame much more similar to its predecessor than the local norm) and unusually low motion for a game view. Duplicate rates up to 20% are treated as frame-rate conversion (25→30 fps repeats 1 frame in 6), not slow motion. Low motion alone can reach at most 0.5, because players are also still before the snap. Speed metrics are disabled above 0.6. |
| **Replay** | 0.55 × slow-motion score + 0.35 if a short full-screen graphic (wipe) is adjacent + 0.20 if bounded by a gradual transition. Replays show "Replay — analysis paused". |
| **Graphics mask** | Pixels that stay constant while the scene moves and are consistently edges, near the frame border, with edges in both directions (text and logos; a straight static sideline is rejected). Skipped when the camera barely moves, because then everything is static. |

## Known limitations (Milestone 1)

* View classification uses image statistics only. Close-up versus sideline is unreliable until person detection
  (Milestone 2); neither gets full analytics, so the confusion has no effect yet.
* Handheld phone video with whip pans and exposure swings is split into more segments than a viewer would perceive.
  Harmless for analysis (tracks reset at a whip pan anyway), but the segment count overstates real cuts.
* Field colour is tuned for green grass and turf. Unusual turf colours need `field_hsv_low/high` adjusted.
* Speed on CPU (4-core test machine): about 1.3 to 1.5 seconds of processing per second of video for Stage 0 plus
  encoding, at 720p60 and 1080p30. Rendering will dominate once detection is added; `--fast` addresses that.

## Roadmap

1. ✅ Skeleton, video round trip, shot boundaries, segment classification, debug overlay
2. Detection and tracking (players, referees), smooth foot markers, team colours
3. Field registration, line of scrimmage, mini-map, screen-space fallback
4. Ball tracking, possession, snap / release / catch / end-of-play events, timeline bar
5. Metrics with confidence (speed, separation, pocket, pass rush, ball carrier, pursuit)
6. Pre-snap read (pose-based stance features) and quarterback vision
7. Transparent config-driven grades, end-of-play card, summary PNG
8. Polish, Streamlit app, screenshots, full tests
9. Evaluation over a folder of clips and a labeling helper

## Licenses

Code: AGPL-3.0-or-later, because the detection stack (Ultralytics YOLO, from Milestone 2) is AGPL-3.0. Font: Inter,
SIL Open Font License 1.1 (`assets/fonts/Inter-LICENSE.txt`). No game footage is included in this repository.
