"""Person detector: a thin wrapper around Ultralytics YOLO.

Until the football-specific fine-tune exists (scripts/finetune_detector.py,
later milestone), this uses the pretrained COCO model's ``person`` class.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from nflclip.config import REPO_ROOT

log = logging.getLogger(__name__)

COCO_PERSON = 0


def resolve_weights(name: str, weights_dir: str) -> str:
    """Path for ``name`` inside ``weights_dir`` (relative to the repo). Ultralytics downloads it there if missing."""
    d = Path(weights_dir)
    d = d if d.is_absolute() else REPO_ROOT / d
    d.mkdir(parents=True, exist_ok=True)
    return str(d / name)


class PersonDetector:
    """YOLO wrapper. ``classes``: class ids to keep (COCO person by default; None = all)."""

    def __init__(self, model: str, weights_dir: str, imgsz: int, conf: float, iou: float, max_det: int,
                 device: str, classes: tuple[int, ...] | None = (COCO_PERSON,)) -> None:
        from ultralytics import YOLO  # noqa: PLC0415  (heavy import, only when detection runs)

        path = resolve_weights(model, weights_dir)
        self.model = YOLO(path)
        self.name = Path(path).name
        self.imgsz, self.conf, self.iou, self.max_det, self.device = imgsz, conf, iou, max_det, device
        self.classes = list(classes) if classes is not None else None
        log.info("Detector %s on %s, imgsz %d", self.name, device, imgsz)

    def predict(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """Return, per image, an (N, 5) float array of ``x1, y1, x2, y2, conf``."""
        if not images:
            return []
        results = self.model.predict(
            images, imgsz=self.imgsz, conf=self.conf, iou=self.iou, classes=self.classes,
            max_det=self.max_det, device=self.device, verbose=False,
        )
        out = []
        for r in results:
            b = r.boxes
            if b is None or len(b) == 0:
                out.append(np.zeros((0, 5), np.float32))
                continue
            xyxy = b.xyxy.cpu().numpy().astype(np.float32)
            conf = b.conf.cpu().numpy().astype(np.float32)[:, None]
            out.append(np.hstack([xyxy, conf]))
        return out


def helmet_weights(weights_dir: str, model: str) -> str | None:
    """Path of the fine-tuned helmet model if present (it can't be downloaded automatically)."""
    d = Path(weights_dir)
    d = d if d.is_absolute() else REPO_ROOT / d
    p = d / model
    return str(p) if p.exists() else None
