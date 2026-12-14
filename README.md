# NFL Clip Analyzer

Give it any NFL game clip (broadcast, All-22 coaches film, a phone video or a social media highlight) and it returns
**the same clip, frame for frame**, with a calm, professional analytical overlay: tracked players and ball, field
mapping, metrics, and transparent grades. Every number on screen comes from measured tracking data and carries a
confidence score; when the data can't support a number, the overlay says so instead of guessing.

> **Status: Milestone 2 of 9 complete.** Video round trip with exact timing, camera-cut detection, segment
> classification, broadcast-graphics mask (Milestone 1), plus player detection, camera-motion-compensated tracking,
> referee separation, team colours and foot markers (Milestone 2). Field mapping arrives in Milestone 3.
> See [Roadmap](#roadmap).

## Installation

Requirements: Python 3.11, ffmpeg (with ffprobe), macOS, Linux or Windows.

```bash
# macOS
brew install python@3.11 ffmpeg
git clone https://github.com/faizasim06-ops/nfl-analyzer.git
cd nfl-analyzer
make setup          # creates .venv and installs pinned dependencies (requirements.txt)
make setup-ml       # adds PyTorch, Ultralytics, lap, scikit-learn (about 1 GB on macOS)
make test           # 34 tests, about 30 seconds
```

Hardware is detected automatically (CUDA, Apple Metal/MPS, or CPU). Without the ML extras the tool still runs Stage 0
and renders the clip; the overlay then says tracking is unavailable. The first analysis downloads the YOLO26 person
detector weights (yolo26n about 5 MB, yolo26s about 20 MB) into `weights/`.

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
| `--no-foot-markers`, `--no-debug-track-ids` | Hide player markers or the debug track ID labels |
| `--no-field-lines`, `--no-line-of-scrimmage`, `--minimap` | Projected yard lines, the line of scrimmage, and the mini-map (off by default) |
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
  detect/          Stage 1: person detector, field hull, jersey and referee appearance cues
  track/           Stage 2: camera motion, BoT-SORT wrapper, stitching, interpolation, smoothing
  teams/           Stage 3: team clustering, display colours
  field/ ball/ pose/ presnap/ qb_vision/ metrics/ grading/   (later milestones)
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

## Stages 1 to 3: detection, tracking, teams

| Step | Method |
| --- | --- |
| **Detection** | Ultralytics YOLO26 "person" class. `--fast`: yolo26n at 960 px on every 2nd frame; `--quality`: yolo26s at 1280 px on every frame. Low confidence threshold (0.10) so partly hidden linemen survive; boxes are then filtered by size, by the field area (convex hull of the grass, so sideline crowds drop out) and by the graphics mask (a detection whose feet fall in the score bug, or that a graphic mostly covers, is ignored). Only game-view segments are processed. |
| **Camera motion** | Corners on the background (players masked out), Lucas-Kanade optical flow, then a RANSAC similarity transform per frame. Chained to the first frame of the segment, this gives "stabilised" coordinates in which a standing player stays put while the camera pans and zooms. |
| **Tracking** | BoT-SORT (Ultralytics implementation) with our precomputed camera motion in place of its own. Afterwards, in stabilised coordinates: fragments are stitched when the gap is short, the distance is reachable at sprint speed and the jersey colour histograms agree; gaps up to 0.6 s are interpolated (and marked as not detected in the report); positions are smoothed with a Savitzky-Golay filter over 0.3 s; tracks shorter than 0.5 s are dropped. |
| **Referees** | A striped-shirt score from three conditions: the torso is achromatic, it has both black and white parts, and the column means vary (vertical stripes; black jerseys with white numbers fail this). |
| **Teams** | Per track, the median non-grass torso colour (taken in RGB, clustered in CIE Lab) is split into two teams with k-means. Team confidence is 1 − d_own / d_other. Display colours keep the jersey hue with bounded saturation and brightness; black or white jerseys use their coloured trim if visible, otherwise soft white or slate. The two display colours are kept at least ΔE 25 apart. |
| **Piles (helmets)** | If `weights/yolo26n-helmet.pt` exists (train it with `make helmet`, see `scripts/train_helmet_detector.py`), a helmet detector runs on the same frames. A person box with two or more helmets in its top part is split into one box per helmet, so a pile of four linemen becomes four tracks instead of one. Without the weights this step is skipped. |
| **Markers** | Anti-aliased, semi-transparent ellipses under each player's feet, sized from the box (capped at half the box height so merged pile boxes don't produce giant rings), fading in and out over 8 frames. |

## Stage 4: field registration

The goal is a homography (a 3×3 matrix) per frame that maps image pixels to field yards, so markers, lines and the
mini-map can be drawn in real field units. It runs on wide game views only; everything else stays in screen space and
the status tag says so.

| Step | Method |
| --- | --- |
| **Line pixels** | White top-hat (bright thin features) with low saturation, inside the grass hull, with player boxes and broadcast graphics masked out. |
| **Yard lines** | Hough segments; RANSAC finds the vanishing point the yard lines share; segments pointing at it are clustered into lines. |
| **Hash rows** | Short marks pointing at the vanishing point (or small dots in zoomed views), grouped into rows with RANSAC. A row only counts if its marks sit on a 1-yard lattice between the yard lines (this rejects yard numbers, logos and crowd). |
| **Which row is which** | NFL fields have four rows of 1-yard marks: both sidelines and both hash rows. With three or more rows, their spacing along a yard line is a perspective-invariant fingerprint (a cross-ratio), so the labelling is read off directly. With only two rows, every labelling is fitted and the one implying a physically plausible camera (consistent focal length) wins; such fits are capped at quality 0.6. Readings that predict a row of marks across open grass where none are seen are penalised, and stray marks of a third row (mostly hidden by players lined up on it) count in favour. |
| **Fit** | Least squares on yard line × row intersections and the snapped 1-yard marks, refined twice. Every yard line must fit within 0.8 yd. Quality comes from the RMS error in yards and the number of points. |
| **Over time** | Keyframes every 0.2 s. Between keyframes the camera motion from Stage 1 carries the homography. Keyframes are aligned to the one most others agree with (same 5-yard line numbering), outliers dropped, then smoothed. A good fit is held for 1 s when lines disappear, or up to 6 s while the camera stays still (players lined up pre-snap hide the lines). |
| **Line of scrimmage** | The pre-snap window is a stretch where most players stand still, followed by a burst of movement (the snap). The line is the x that best separates the two teams' front players; the offense is the team with more players on it; direction of play points away from the offense's backfield. Each comes with a confidence and is omitted when too low. |
| **Mini-map** | With `--minimap`, a top-down panel stays on screen through every wide game view. Mapped frames show players as solid dots. Frames past the hold limit show rings labelled "Estimated positions": the last fit carried by camera motion, and never used for any number. Frames with no fit at all in the segment show "Field not mapped". |
| **Off-field people** | Tracks whose mapped feet are mostly outside the sidelines (photographers, coaches) get the `off_field` role: no marker, not on the mini-map, not used for the line of scrimmage. |

**Field x is relative.** Yard numbers aren't read yet, so x = 0 is just the first yard line the fit used (always a
5-yard line). Distances and speeds are correct; "the 35-yard line" is not known. Reading the painted numbers is a
later improvement.

Every frame's homography, its quality and whether it was fitted or carried is in the report (`field_frames`), and
every track point has `field_x_yd` / `field_y_yd` where the frame is mapped.

## Public-data models (Milestone 7)

Calibrated models trained only on public nflverse data (play-by-play, participation, FTN charting), with no video
and no NFL competition tracking data. They supply the probabilities the QB decision analysis needs: expected points
(and EPA), completion probability, expected YAC, interception-worthy probability, and three pre-snap models
(run/pass, blitz, man vs zone).

```bash
make models          # or: python -m nflclip.pubmodels fetch && python -m nflclip.pubmodels train
```

`fetch` downloads about 240 MB into `data/nflverse/` (git-ignored) and records each file's SHA-256. `train` takes
under a minute on a laptop CPU, writes fitted models to `out/m7/models/` and the results to
[`reports/m7/REPORT.md`](reports/m7/REPORT.md) with reliability plots. Runs are deterministic (fixed seed).

Method: whole-season splits (train 2016 to 2023, validation 2024, test 2025), early stopping on held-out training
games, isotonic calibration fitted on the validation season, a simple baseline for every model, game-level bootstrap
intervals, and a leakage audit (each model's features come from a whitelist in `config/pubmodels.yaml`; a unit test
fails if any is an outcome column or, for pre-snap models, anything known only after the snap).

Results on the 2025 test season (full table and caveats in the report):

| Model | Test metric | Baseline | nflfastR (cross-check) |
| --- | --- | --- | --- |
| Expected points | log loss 1.206 | 1.413 (bucket averages) | 1.260 |
| Completion probability | Brier 0.195, ECE 0.014 | 0.211 (air-yards buckets) | log loss within 0.002 |
| Expected YAC | MAE 3.63 yd | 3.81 yd | RMSE 6.14 vs 6.17 |
| Interception-worthy | Brier 0.0306 | 0.0309 | none |
| Pre-snap run/pass | Brier 0.163, ECE 0.017 | 0.206 (down and distance) | log loss 0.489 vs 0.522 |
| Blitz | Brier 0.135 | 0.141 | none |
| Man vs zone | Brier 0.197 | 0.211 (team tendency) | none |

All nine models beat their baselines with 95% intervals that exclude zero. Limits: these are play-level models;
the 2025 season was scored more than once during development (the report lists each run and why); man/zone labels
drift between seasons, so that model is a tendency with ECE about 0.03.

## Known limitations (Milestone 3)

* Field x is relative (see above), and the near/far sideline can be confused in a two-row fit, which mirrors y.
  Distances are unaffected.
* Tight broadcast shots after the snap often show only one row of marks; the fit is held for 1 s and then the
  segment falls back to screen space for the rest of the play.
* End-zone camera angles: painted end zones still aren't counted as field (see Milestone 2) and the goalposts split
  the hash rows, so registration is weaker there (about 60% of frames mapped on the test clip).
* Teams with similar light jerseys: only one team can be drawn white; the other uses its trim colour.

## Known limitations (Milestone 2)

* (Fixed in Milestone 3) Everything was in screen space.
* Painted end zones aren't counted as field, so an end-zone camera angle full of blue or red paint can be classified
  as crowd and gets no tracking.
* Piles merge several players into one box; tracks there fragment and swap. (Milestone 3 adds helmet-based
  splitting; see Stages 1 to 3.)
* Referee detection is unreliable at All-22 distance (stripes are 1 to 2 pixels wide). A fine-tuned referee class is
  planned.
* Team 0 / team 1 labels are per camera segment; linking them across cuts comes with offense/defense detection.
* Speed on CPU (4-core test machine, `--fast`): about 3 seconds of processing per second of 1080p30 video, 1.1 s per
  second at 720p60 All-22. Apple MPS should be roughly 3× faster for detection.

## Known limitations (Milestone 1)

* View classification uses image statistics only. Close-up versus sideline is unreliable until person detection
  (Milestone 2); neither gets full analytics, so the confusion has no effect yet.
* Handheld phone video with whip pans and exposure swings is split into more segments than a viewer would perceive.
  Harmless for analysis (tracks reset at a whip pan anyway), but the segment count overstates real cuts.
* Field colour is tuned for green grass and turf. Unusual turf colours need `field_hsv_low/high` adjusted.
* Speed on CPU (4-core test machine): about 1.3 to 1.5 seconds of processing per second of video for Stage 0 plus
  encoding, at 720p60 and 1080p30.

## Roadmap

1. ✅ Skeleton, video round trip, shot boundaries, segment classification, debug overlay
2. ✅ Detection and tracking (players, referees), smooth foot markers, team colours
3. ✅ Field registration, line of scrimmage, mini-map, screen-space fallback
4. Ball tracking, possession, snap / release / catch / end-of-play events, timeline bar
5. Metrics with confidence (speed, separation, pocket, pass rush, ball carrier, pursuit)
6. Pre-snap read (pose-based stance features) and quarterback vision
7. Transparent config-driven grades, end-of-play card, summary PNG
8. Polish, Streamlit app, screenshots, full tests
9. Evaluation over a folder of clips and a labeling helper

## Licenses

Code: AGPL-3.0-or-later, because the detection stack (Ultralytics YOLO, from Milestone 2) is AGPL-3.0. Font: Inter,
SIL Open Font License 1.1 (`assets/fonts/Inter-LICENSE.txt`). No game footage is included in this repository.

Data for the Milestone 7 models is downloaded, not committed: nflverse play-by-play and participation (NFL data
redistributed by [nflverse](https://github.com/nflverse/nflverse-data)) and FTN charting data (CC BY-SA 4.0,
© FTN Data, via nflverse). Only fitted metrics and plots are published here.
