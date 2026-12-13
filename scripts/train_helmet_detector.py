"""Fine-tune a small YOLO26 helmet detector on the public NFL helmet dataset.

Why helmets: in piles the player boxes overlap so much that the tracker swaps
IDs. Helmets are small, rigid and rarely hidden behind each other, so a helmet
detector gives the tracker one separable point per player.

Steps (each can be run alone; ``all`` runs them in order)::

    python scripts/train_helmet_detector.py download   # Roboflow export, ~1.24 GB
    python scripts/train_helmet_detector.py prepare    # merge 5 classes -> "helmet", sample subsets
    python scripts/train_helmet_detector.py train      # fine-tune yolo26n
    python scripts/train_helmet_detector.py evaluate   # full held-out test split -> metrics.json

The Roboflow key is read from the environment variable named in
``config/helmet_train.yaml`` (``ROBOFLOW_API_KEY``) and is never printed or saved.
Data, runs and weights stay outside the repo; nothing here should be committed.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "helmet_train.yaml"
SPLITS = {"train": "train", "val": "valid", "test": "test"}  # ours -> Roboflow folder name


# ------------------------------------------------------------------ config ---


def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _dir(cfg: dict, key: str, override: str | None) -> Path:
    return Path(override or cfg["paths"][key]).expanduser().resolve()


# ---------------------------------------------------------------- download ---


def _api_get(url: str, key: str, timeout: float = 120) -> dict:
    """GET a Roboflow API URL with the key, keeping the key out of any error text."""
    try:
        with urllib.request.urlopen(f"{url}?api_key={key}", timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Roboflow API error {e.code} for {url}") from None
    except urllib.error.URLError as e:
        raise SystemExit(f"Roboflow API unreachable ({e.reason}) for {url}") from None


def download(cfg: dict, raw_dir: Path) -> None:
    ds = cfg["dataset"]
    if (raw_dir / "data.yaml").exists():
        print(f"Dataset already present in {raw_dir}")
        return
    key = os.environ.get(ds["api_key_env"], "").strip()
    if not key:
        raise SystemExit(f"Set {ds['api_key_env']} in the environment (free key from app.roboflow.com).")

    base = f"https://api.roboflow.com/{ds['workspace']}/{ds['project']}"
    meta = _api_get(base, key).get("project", {})
    print(f"Dataset: {meta.get('name')} | license: {meta.get('license')} | images: {meta.get('images')}")
    export = _api_get(f"{base}/{ds['version']}/{ds['export_format']}", key).get("export", {})
    link = export.get("link")
    if not link:
        raise SystemExit("Roboflow did not return an export link (export may still be generating; retry).")
    print(f"Downloading export ({export.get('size', 0):.0f} MB) ...")

    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir.with_suffix(".zip.part")
    with urllib.request.urlopen(link, timeout=600) as r, open(zip_path, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 22)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(raw_dir)
    zip_path.unlink()
    print(f"Extracted to {raw_dir}")


# ----------------------------------------------------------------- prepare ---


def _pairs(split_dir: Path) -> list[tuple[Path, Path]]:
    imgs = sorted(p for p in (split_dir / "images").iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    return [(p, split_dir / "labels" / f"{p.stem}.txt") for p in imgs]


def _merge_classes(src: Path, dst: Path) -> int:
    """Copy a YOLO label file with every class id set to 0. Returns the box count."""
    lines = []
    if src.exists():
        for line in src.read_text().splitlines():
            parts = line.split()
            if len(parts) == 5:
                lines.append(" ".join(["0", *parts[1:]]))
    dst.write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def prepare(cfg: dict, raw_dir: Path, out_dir: Path) -> Path:
    if not (raw_dir / "data.yaml").exists():
        raise SystemExit(f"No dataset in {raw_dir}; run the download step first.")
    sub = cfg["subset"]
    limits = {"train": sub["train_images"], "val": sub["val_images"], "test": 0}
    rng = random.Random(sub["seed"])
    if out_dir.exists():
        shutil.rmtree(out_dir)

    stats = {}
    for ours, theirs in SPLITS.items():
        pairs = _pairs(raw_dir / theirs)
        n = limits[ours]
        if n and n < len(pairs):
            pairs = sorted(rng.sample(pairs, n))
        (out_dir / ours / "images").mkdir(parents=True)
        (out_dir / ours / "labels").mkdir(parents=True)
        boxes = 0
        for img, lbl in pairs:
            (out_dir / ours / "images" / img.name).symlink_to(img)
            boxes += _merge_classes(lbl, out_dir / ours / "labels" / f"{img.stem}.txt")
        stats[ours] = {"images": len(pairs), "boxes": boxes}
        print(f"{ours:5s}: {len(pairs):5d} images, {boxes:6d} helmet boxes")

    data_yaml = out_dir / "data.yaml"
    data_yaml.write_text(yaml.safe_dump({
        "path": str(out_dir),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {0: cfg["dataset"]["class_name"]},
    }, sort_keys=False))
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    return data_yaml


# ------------------------------------------------------------ train / eval ---


def _device(preferred: str | None) -> str:
    sys.path.insert(0, str(REPO_ROOT))
    from nflclip.utils.device import detect_device  # noqa: PLC0415

    return detect_device(preferred)


def train(cfg: dict, prepared_dir: Path, runs_dir: Path, name: str, device: str | None,
          epochs: int | None) -> Path:
    from ultralytics import YOLO  # noqa: PLC0415  (heavy optional import)

    t = dict(cfg["train"])
    model_name = t.pop("model")
    if epochs is not None:
        t["epochs"] = epochs
    model = YOLO(model_name)
    model.train(
        data=str(prepared_dir / "data.yaml"),
        project=str(runs_dir),
        name=name,
        exist_ok=True,
        device=_device(device),
        single_cls=True,
        plots=True,
        **t,
    )
    best = runs_dir / name / "weights" / "best.pt"
    print(f"Best weights: {best}")
    return best


def evaluate(cfg: dict, prepared_dir: Path, weights: Path, device: str | None, out_json: Path) -> dict:
    from ultralytics import YOLO  # noqa: PLC0415

    e = cfg["evaluate"]
    model = YOLO(str(weights))
    m = model.val(
        data=str(prepared_dir / "data.yaml"),
        split="test",
        imgsz=cfg["train"]["imgsz"],
        batch=cfg["train"]["batch"],
        conf=e["conf"],
        iou=e["iou"],
        max_det=cfg["train"]["max_det"],
        device=_device(device),
        project=str(out_json.parent),
        name="test_eval",
        exist_ok=True,
        plots=True,
    )
    stats = json.loads((prepared_dir / "stats.json").read_text())
    result = {
        "weights": str(weights),
        "split": "test",
        "images": stats["test"]["images"],
        "boxes": stats["test"]["boxes"],
        "imgsz": cfg["train"]["imgsz"],
        "precision": round(float(m.box.mp), 4),
        "recall": round(float(m.box.mr), 4),
        "mAP50": round(float(m.box.map50), 4),
        "mAP50_95": round(float(m.box.map), 4),
        "ms_per_image_inference": round(float(m.speed["inference"]), 1),
        "device": _device(device),
    }
    out_json.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


# --------------------------------------------------------------------- CLI ---


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["download", "prepare", "train", "evaluate", "all"])
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--raw-dir", help="override paths.raw_dir")
    ap.add_argument("--prepared-dir", help="override paths.prepared_dir")
    ap.add_argument("--runs-dir", help="override paths.runs_dir")
    ap.add_argument("--name", default="yolo26n_helmet", help="run name under runs_dir")
    ap.add_argument("--device", help="cuda / mps / cpu (default: best available)")
    ap.add_argument("--epochs", type=int, help="override train.epochs")
    ap.add_argument("--weights", type=Path, help="weights to evaluate (default: this run's best.pt)")
    ap.add_argument("--install-to", type=Path,
                    help="after training, copy best.pt here (e.g. weights/yolo26n-helmet.pt; git-ignored)")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    raw = _dir(cfg, "raw_dir", a.raw_dir)
    prepared = _dir(cfg, "prepared_dir", a.prepared_dir)
    runs = _dir(cfg, "runs_dir", a.runs_dir)
    weights = a.weights or runs / a.name / "weights" / "best.pt"

    if a.step in ("download", "all"):
        download(cfg, raw)
    if a.step in ("prepare", "all"):
        prepare(cfg, raw, prepared)
    if a.step in ("train", "all"):
        weights = train(cfg, prepared, runs, a.name, a.device, a.epochs)
        if a.install_to:
            a.install_to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(weights, a.install_to)
            print(f"Installed {a.install_to}")
    if a.step in ("evaluate", "all"):
        evaluate(cfg, prepared, weights, a.device, runs / a.name / "test_metrics.json")


if __name__ == "__main__":
    main()
