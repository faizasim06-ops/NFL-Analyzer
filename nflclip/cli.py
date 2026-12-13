"""Command-line interface: ``python -m nflclip analyze input.mp4 -o output.mp4``."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Annotated

import typer
from tqdm import tqdm

from nflclip.config import load_pipeline_config
from nflclip.export.verify import VerificationError
from nflclip.ingest.probe import ProbeError
from nflclip.pipeline import AnalyzeOptions, analyze
from nflclip.utils.device import describe_hardware

app = typer.Typer(add_completion=False, help="NFL Clip Analyzer: analytical overlays for NFL game clips.")

STAGE_LABELS = {"ingest": "Analysing clip", "detect": "Detecting players", "field": "Mapping the field",
                "render": "Rendering overlay"}


class _Progress:
    """One tqdm bar per stage, with elapsed time and estimated time remaining."""

    def __init__(self) -> None:
        self.bar: tqdm | None = None
        self.stage: str | None = None

    def __call__(self, stage: str, done: int, total: int) -> None:
        if stage != self.stage:
            self.close()
            self.stage = stage
            self.bar = tqdm(total=total, desc=STAGE_LABELS.get(stage, stage), unit="frame",
                            bar_format="{desc:<18} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} "
                                       "[{elapsed}<{remaining}, {rate_fmt}]")
        assert self.bar is not None
        self.bar.update(done - self.bar.n)

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()
            self.bar = None


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command("analyze")
def analyze_cmd(
    input_path: Annotated[Path, typer.Argument(help="Input clip (mp4, mov, webm, mkv, ...).", exists=True)],
    output: Annotated[Path, typer.Option("-o", "--output", help="Output video path (.mp4).")] = Path("output.mp4"),
    fast: Annotated[bool, typer.Option("--fast", help="Smaller models, detect every other frame.")] = False,
    quality: Annotated[bool, typer.Option("--quality", help="Larger models, every frame.")] = False,
    device: Annotated[str | None, typer.Option(help="Force cuda, mps or cpu (default: auto).")] = None,
    cache_dir: Annotated[Path, typer.Option(help="Stage cache directory.")] = Path(".cache"),
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Recompute every stage.")] = False,
    debug_segments: Annotated[bool | None, typer.Option(
        "--debug-segments/--no-debug-segments", help="Segment debug panel.")] = None,
    status_tag: Annotated[bool | None, typer.Option(
        "--status-tag/--no-status-tag", help="Analysis status tag.")] = None,
    graphics_mask_outline: Annotated[bool | None, typer.Option(
        "--graphics-mask-outline/--no-graphics-mask-outline", help="Outline detected broadcast graphics.")] = None,
    foot_markers: Annotated[bool | None, typer.Option(
        "--foot-markers/--no-foot-markers", help="Team-coloured markers under players.")] = None,
    debug_track_ids: Annotated[bool | None, typer.Option(
        "--debug-track-ids/--no-debug-track-ids", help="Track ID next to each marker.")] = None,
    field_lines: Annotated[bool | None, typer.Option(
        "--field-lines/--no-field-lines", help="Projected yard lines (registration check).")] = None,
    line_of_scrimmage: Annotated[bool | None, typer.Option(
        "--line-of-scrimmage/--no-line-of-scrimmage", help="Line of scrimmage on mapped frames.")] = None,
    minimap: Annotated[bool | None, typer.Option(
        "--minimap/--no-minimap", help="Top-down mini-map of all players (mapped frames).")] = None,
    verbose: Annotated[bool, typer.Option("-v", "--verbose")] = False,
) -> None:
    """Analyse a clip and write the annotated video plus a JSON report."""
    _setup_logging(verbose)
    if fast and quality:
        raise typer.BadParameter("Choose either --fast or --quality, not both")
    dev_hint = describe_hardware()
    mode = "quality" if quality else "fast" if fast else ("quality" if "cuda" in dev_hint else "fast")
    elements = {
        k: v for k, v in {
            "debug_segments": debug_segments, "status_tag": status_tag,
            "graphics_mask_outline": graphics_mask_outline, "foot_markers": foot_markers,
            "debug_track_ids": debug_track_ids, "field_lines": field_lines,
            "line_of_scrimmage": line_of_scrimmage, "minimap": minimap,
        }.items() if v is not None
    }
    typer.echo(f"Hardware: {dev_hint}. Mode: {mode}.")
    progress = _Progress()
    try:
        result = analyze(
            input_path, output,
            AnalyzeOptions(mode=mode, device=device, cache_dir=cache_dir, use_cache=not no_cache,
                           elements=elements),
            progress,
        )
    except VerificationError as exc:
        progress.close()
        typer.secho(f"FAILED: {exc}", fg="red", err=True)
        raise typer.Exit(2) from exc
    except ProbeError as exc:
        progress.close()
        typer.secho(f"Cannot read input: {exc}", fg="red", err=True)
        raise typer.Exit(1) from exc
    progress.close()
    v = result.verification
    typer.echo(
        f"Wrote {result.video} ({v.output_frames} frames, {v.output_size[0]}x{v.output_size[1]}, "
        f"{v.output_duration_s:.3f} s, {v.output_audio_streams} audio stream(s)) in {result.seconds:.1f} s"
    )
    typer.echo(f"Report: {result.report}")
    tr = result.tracking
    typer.echo(f"Tracks: {len(tr.tracks)} ({sum(t.role == 'referee' for t in tr.tracks)} referees, "
               f"{sum(t.role == 'off_field' for t in tr.tracks)} off field), "
               f"detector {tr.detector}, stride {tr.detect_stride}")
    fields = {f.segment: f for f in result.field.segments}
    boards = {r.segment: r for r in result.scoreboard.reads} if result.scoreboard else {}
    for s in result.ingest.segments:
        f = fields.get(s.index)
        fdesc = ""
        if f is not None:
            fdesc = f"  field {f.status.value} {100 * f.mapped_fraction:.0f}%"
            if f.los_x is not None:
                fdesc += f", LOS x={f.los_x:.1f} yd"
        sb = boards.get(s.index)
        if sb is not None and sb.down is not None:
            dist = "Goal" if sb.goal_to_go else ("inches" if sb.distance == 0 else sb.distance)
            fdesc += f"  [{sb.down} & {dist}" + (f", Q{sb.quarter} {sb.clock_at_start}" if sb.quarter and sb.clock_at_start else "") + "]"
        typer.echo(
            f"  segment {s.index + 1}: {s.start_s:6.2f}-{s.end_s:6.2f}s  {s.seg_type.value:<11} "
            f"conf {s.type_confidence:.2f}  slowmo {s.slowmo_score:.2f}{'  REPLAY' if s.is_replay else ''}{fdesc}"
        )


@app.command("probe")
def probe_cmd(
    input_path: Annotated[Path, typer.Argument(exists=True)],
    segments: Annotated[bool, typer.Option(help="Also run shot detection and classification.")] = True,
) -> None:
    """Print clip metadata (and segments) as JSON, without rendering."""
    _setup_logging(False)
    from nflclip.ingest import probe_clip, run_ingest  # noqa: PLC0415

    if segments:
        res = run_ingest(str(input_path), load_pipeline_config())
        out = json.loads(res.model_dump_json(exclude={"clip": {"frame_pts"}, "shot_scores": True}))
    else:
        out = json.loads(probe_clip(input_path).model_dump_json(exclude={"frame_pts"}))
    json.dump(out, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    app()
