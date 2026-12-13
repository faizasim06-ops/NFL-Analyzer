"""Hardware detection: CUDA, Apple Metal (MPS) or CPU.

PyTorch is an optional dependency until Milestone 2 (detection). When it is not
installed this reports CPU, which is what the ingest stage runs on anyway.
"""

from __future__ import annotations

import logging
import platform

log = logging.getLogger(__name__)


def detect_device(preferred: str | None = None) -> str:
    """Return ``"cuda"``, ``"mps"`` or ``"cpu"``.

    ``preferred`` forces a device (for example from ``--device``); it is checked
    for availability and falls back to the best available device with a warning.
    """
    try:
        import torch  # noqa: PLC0415  (optional heavy import)
    except ImportError:
        if preferred not in (None, "cpu"):
            log.warning("PyTorch not installed; requested device %r unavailable, using CPU", preferred)
        return "cpu"

    available = ["cpu"]
    if torch.cuda.is_available():
        available.insert(0, "cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        available.insert(0, "mps")

    if preferred:
        if preferred in available:
            return preferred
        log.warning("Requested device %r unavailable (have %s); falling back", preferred, available)
    return available[0]


def describe_hardware() -> str:
    """One-line human description, shown at the start of a run."""
    dev = detect_device()
    return f"{platform.system()} {platform.machine()}, device={dev}"
