"""On-disk cache of stage outputs: ``.cache/<clip-sha256>/<stage>-<config-hash>.<ext>``.

Each stage's output is keyed by the clip's content hash *and* a hash of the
config sections that affect it, so editing (say) the theme reruns only
rendering while detection results are reused.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TypeVar

import pandas as pd
from pydantic import BaseModel

log = logging.getLogger(__name__)
M = TypeVar("M", bound=BaseModel)


class StageCache:
    def __init__(self, root: Path, clip_sha256: str, enabled: bool = True) -> None:
        self.dir = Path(root) / clip_sha256[:16]
        self.enabled = enabled
        if enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, stage: str, key: str, ext: str) -> Path:
        return self.dir / f"{stage}-{key}.{ext}"

    # Pydantic models (small, structured outputs) -> JSON
    def load_model(self, stage: str, key: str, model: type[M]) -> M | None:
        p = self._path(stage, key, "json")
        if not (self.enabled and p.exists()):
            return None
        try:
            return model.model_validate_json(p.read_text(encoding="utf-8"))
        except Exception as exc:  # stale schema: recompute rather than crash
            log.warning("Ignoring unreadable cache %s (%s)", p.name, exc)
            return None

    def save_model(self, stage: str, key: str, obj: BaseModel) -> None:
        if self.enabled:
            p = self._path(stage, key, "json")
            p.write_text(obj.model_dump_json(indent=1), encoding="utf-8")

    # DataFrames (per-frame tables) -> Parquet
    def load_frame(self, stage: str, key: str) -> pd.DataFrame | None:
        p = self._path(stage, key, "parquet")
        return pd.read_parquet(p) if self.enabled and p.exists() else None

    def save_frame(self, stage: str, key: str, df: pd.DataFrame) -> None:
        if self.enabled:
            df.to_parquet(self._path(stage, key, "parquet"), index=False)

    def save_json(self, name: str, data: dict) -> Path:
        p = self.dir / name
        p.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return p
