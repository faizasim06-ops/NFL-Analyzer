"""Generate synthetic test clips that exercise the video round trip and Stage 0.

These are *not* football footage. They are simple drawn scenes (a green field
with yard lines and moving player-like ellipses, a crowd texture, a full-screen
graphic, a close-up) arranged with known camera cuts, a slow-motion replay, a
static score bug, odd sizes, variable frame rate, a rotation flag, and several
containers and audio codecs. Because the ground truth is known, they make good
regression tests for timing, audio and cut detection.

Usage::

    python scripts/make_synthetic_clips.py --out tests/data/synthetic
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

Scene = Callable[[float, int, int], np.ndarray]  # (t_seconds, width, height) -> BGR


# ------------------------------------------------------------------ scenes ---


def _grass(w: int, h: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.zeros((h, w, 3), np.uint8)
    base[:] = (40, 120, 45)  # BGR grass
    noise = rng.normal(0, 7, (h, w, 1)).astype(np.int16)
    stripes = ((np.arange(w)[None, :, None] // max(8, w // 12)) % 2 * 10).astype(np.int16)
    return np.clip(base.astype(np.int16) + noise + stripes, 0, 255).astype(np.uint8)


def field_scene(pan_px_per_s: float = 60.0, players: int = 22, seed: int = 1, speed: float = 1.0) -> Scene:
    """Wide view: yard lines every 5 'yards', ellipse players drifting, camera panning."""
    rng = np.random.default_rng(seed)
    start = rng.uniform(0.2, 0.8, (players, 2))
    vel = rng.uniform(-0.08, 0.08, (players, 2))
    colors = [(230, 230, 230) if i % 2 else (40, 40, 150) for i in range(players)]
    cache: dict[tuple[int, int], np.ndarray] = {}

    def draw(t: float, w: int, h: int) -> np.ndarray:
        t = t * speed
        key = (w, h)
        if key not in cache:
            cache[key] = _grass(w * 2, h, seed)
        world = cache[key]
        off = int(pan_px_per_s * t * w / 1280) % w
        img = world[:, off : off + w].copy()
        spacing = w / 8
        x0 = -(pan_px_per_s * t * w / 1280) % spacing
        lw = max(1, w // 400)
        for k in range(10):
            x = int(x0 + k * spacing)
            cv2.line(img, (x - h // 10, 0), (x + h // 10, h), (235, 235, 235), lw, cv2.LINE_AA)
        cv2.line(img, (0, int(h * 0.08)), (w, int(h * 0.08)), (235, 235, 235), lw, cv2.LINE_AA)
        cv2.line(img, (0, int(h * 0.95)), (w, int(h * 0.95)), (235, 235, 235), lw, cv2.LINE_AA)
        pos = (start + vel * t) % 1.0
        for (px, py), c in zip(pos, colors, strict=True):
            cx, cy = int(px * w), int(0.15 * h + py * 0.75 * h)
            ax, ay = max(2, w // 160), max(4, h // 40)
            cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, c, -1, cv2.LINE_AA)
        return img

    return draw


def closeup_scene(seed: int = 3) -> Scene:
    """Tight shot: grass filling the frame, one large player shape, no lines."""
    def draw(t: float, w: int, h: int) -> np.ndarray:
        img = _grass(w, h, seed)
        cx = int(w * (0.45 + 0.05 * np.sin(t * 2)))
        cv2.ellipse(img, (cx, h // 2), (w // 10, h // 3), 0, 0, 360, (40, 40, 150), -1, cv2.LINE_AA)
        cv2.circle(img, (cx, h // 2 - h // 3), w // 22, (200, 200, 200), -1, cv2.LINE_AA)
        return img
    return draw


def crowd_scene(seed: int = 4) -> Scene:
    """Stands full of people: dense, colourful, high-texture, little green."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (900, 2))
    cols = rng.integers(30, 255, (900, 3))

    def draw(t: float, w: int, h: int) -> np.ndarray:
        img = np.full((h, w, 3), (60, 50, 45), np.uint8)
        r = max(2, w // 90)
        jitter = np.sin(t * 6 + pts[:, 0] * 30)[:, None] * 0.003
        for (x, y), c in zip(pts + jitter, cols, strict=True):
            cv2.circle(img, (int(x * w), int(y * h)), r, tuple(int(v) for v in c), -1)
        return img
    return draw


def graphic_scene(text: str = "REPLAY") -> Scene:
    """Full-screen broadcast graphic (flat colour + big text), used as a replay wipe."""
    def draw(t: float, w: int, h: int) -> np.ndarray:
        img = np.full((h, w, 3), (90, 40, 20), np.uint8)
        cv2.rectangle(img, (0, int(h * 0.4)), (w, int(h * 0.6)), (200, 200, 200), -1)
        scale = h / 300
        cv2.putText(img, text, (int(w * 0.3), int(h * 0.55)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (60, 30, 10), max(1, int(scale * 2)), cv2.LINE_AA)
        return img
    return draw


def score_bug(img: np.ndarray) -> None:
    """Static score bug in the bottom-left corner, burned into every frame."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = int(w * 0.03), int(h * 0.86), int(w * 0.33), int(h * 0.94)
    cv2.rectangle(img, (x0, y0), (x1, y1), (25, 25, 25), -1)
    s = h / 900
    cv2.putText(img, "HOME 14  AWAY 10  Q3 4:12", (x0 + int(w * 0.01), y1 - int(h * 0.025)),
                cv2.FONT_HERSHEY_SIMPLEX, s, (240, 240, 240), max(1, int(2 * s)), cv2.LINE_AA)


# ------------------------------------------------------------------ writing --


@dataclass
class Shot:
    scene: Scene
    seconds: float
    slowmo_factor: int = 1  # >1 repeats each frame (frame-doubling slow motion)
    label: str = ""


def write_video(path: Path, shots: list[Shot], w: int, h: int, rate: Fraction, *, bug: bool,
                vfr: bool = False, codec: str = "libx264", pix_fmt: str = "yuv420p",
                fmt: str | None = None) -> list[dict]:
    """Write a video-only file; return ground-truth segments (start frame, label)."""
    tb = Fraction(1, 90000)
    container = av.open(str(path), "w", format=fmt)
    stream = container.add_stream(codec, rate=rate)
    stream.width, stream.height, stream.pix_fmt = w, h, pix_fmt
    stream.time_base = tb
    stream.codec_context.time_base = tb
    if codec == "libx264":
        stream.options = {"crf": "22", "preset": "veryfast"}
    truth, frame_i, pts = [], 0, 0
    step = int(round(tb**-1 / rate))
    for shot in shots:
        truth.append({"start_frame": frame_i, "label": shot.label or "shot"})
        n = int(round(shot.seconds * float(rate)))
        for k in range(n):
            t_scene = (k // shot.slowmo_factor) / float(rate)
            img = shot.scene(t_scene, w, h)
            if bug:
                score_bug(img)
            fr = av.VideoFrame.from_ndarray(img, format="bgr24")
            fr.pts, fr.time_base = pts, tb
            for p in stream.encode(fr):
                container.mux(p)
            # VFR: alternate short and long intervals (avg stays near `rate`).
            pts += int(step * (0.6 if frame_i % 3 == 0 else 1.2)) if vfr else step
            frame_i += 1
    for p in stream.encode(None):
        container.mux(p)
    container.close()
    return truth


def add_audio(video: Path, out: Path, codec: str, extra: list[str] | None = None,
              rotation: int | None = None) -> None:
    dur = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True).stdout.strip()
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if rotation is not None:
        cmd += ["-display_rotation", str(rotation)]
    cmd += ["-i", str(video), "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={dur}",
            "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", codec, *(extra or []), str(out)]
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("tests/data/synthetic"))
    ap.add_argument("--only", nargs="*", help="Generate only these clip names")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    truth: dict[str, list[dict]] = {}

    def want(name: str) -> bool:
        return not args.only or name in args.only

    with tempfile.TemporaryDirectory() as tmp:
        tmpd = Path(tmp)
        if want("all22_wide"):
            v = tmpd / "a.mp4"
            truth["all22_wide.mp4"] = write_video(
                v, [Shot(field_scene(90), 6, label="wide_game")], 1280, 720, Fraction(30), bug=False)
            add_audio(v, args.out / "all22_wide.mp4", "aac")

        if want("broadcast_cuts"):
            v = tmpd / "b.mp4"
            shots = [
                Shot(field_scene(70, seed=1), 3.0, label="wide_game"),
                Shot(closeup_scene(), 1.5, label="tight_game"),
                Shot(crowd_scene(), 1.5, label="crowd"),
                Shot(graphic_scene(), 0.5, label="graphic"),
                Shot(field_scene(70, seed=1), 2.0, slowmo_factor=3, label="wide_game_replay"),
                Shot(field_scene(110, seed=5), 1.6, label="wide_game"),
            ]
            truth["broadcast_cuts.mp4"] = write_video(v, shots, 1920, 1080, Fraction(30000, 1001), bug=True)
            add_audio(v, args.out / "broadcast_cuts.mp4", "aac", ["-ac", "2"])

        if want("phone_vertical_vfr"):
            v = tmpd / "c.mp4"
            truth["phone_vertical_vfr.mov"] = write_video(
                v, [Shot(field_scene(150, seed=7), 4, label="wide_game")], 1280, 720, Fraction(30),
                bug=False, vfr=True)
            add_audio(v, args.out / "phone_vertical_vfr.mov", "aac", rotation=90)

        if want("lowres_webm"):
            v = tmpd / "d.webm"
            truth["lowres_vp9_opus.webm"] = write_video(
                v, [Shot(field_scene(80, seed=9), 2.5, label="wide_game"), Shot(crowd_scene(8), 1.5, label="crowd")],
                426, 240, Fraction(24), bug=True, codec="libvpx-vp9", fmt="webm")
            add_audio(v, args.out / "lowres_vp9_opus.webm", "libopus")

        if want("odd_noaudio"):
            truth["odd_size_noaudio.mkv"] = write_video(
                args.out / "odd_size_noaudio.mkv", [Shot(field_scene(60, seed=11), 2, label="wide_game")],
                853, 480, Fraction(25), bug=False, pix_fmt="yuv444p", fmt="matroska")

    (args.out / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    print(f"Wrote {len(truth)} clips to {args.out}")


if __name__ == "__main__":
    main()
