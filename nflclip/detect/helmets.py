"""Split merged person boxes in piles using helmet detections.

The COCO person detector often returns one box for two or three linemen locked
together. Helmets stay separate in a pile (they are small, rigid and on top),
so a person box that contains two or more helmets in its upper part is replaced
by one box per helmet: centred on the helmet, as wide as one player, from the
helmet down to the bottom of the original box. A clearly detected helmet with
no person box around it (a player buried in a pile) gets a box of its own, sized
from the helmet.

The helmet model is ``scripts/train_helmet_detector.py``'s output
(``weights/yolo26n-helmet.pt``). Without it this step is skipped.
"""

from __future__ import annotations

import logging

import numpy as np

from nflclip.config import HelmetCfg

log = logging.getLogger(__name__)


def split_by_helmets(boxes: np.ndarray, helmets: np.ndarray, cfg: HelmetCfg) -> tuple[np.ndarray, np.ndarray]:
    """Return (boxes, source) where source is 0 = detector box, 1 = split from a pile, 2 = from a lone helmet.

    ``boxes``: (N, 5) x1, y1, x2, y2, conf for people. ``helmets``: (M, 5) likewise for helmets.
    """
    if len(helmets) == 0:
        return boxes, np.zeros(len(boxes), np.int8)
    hc = np.stack([(helmets[:, 0] + helmets[:, 2]) / 2, (helmets[:, 1] + helmets[:, 3]) / 2], 1)
    hh = helmets[:, 3] - helmets[:, 1]
    used = np.zeros(len(helmets), bool)
    out, src = [], []
    for b in boxes:
        x1, y1, x2, y2, conf = b
        h = y2 - y1
        inside = (hc[:, 0] >= x1) & (hc[:, 0] <= x2) & (hc[:, 1] >= y1 - cfg.top_slack * h) \
            & (hc[:, 1] <= y1 + cfg.head_zone * h) & (helmets[:, 4] >= cfg.min_conf)
        idx = np.nonzero(inside)[0]
        used[idx] = True
        if len(idx) < 2:
            out.append(b)
            src.append(0)
            continue
        # One box per helmet. Width: one body (relative to helmet size), at most the original box.
        for k in idx:
            w = min(x2 - x1, cfg.body_width_helmets * hh[k])
            cx = hc[k, 0]
            top = helmets[k, 1]
            out.append([max(x1, cx - w / 2), top, min(x2, cx + w / 2), y2, min(conf, helmets[k, 4])])
            src.append(1)
    if cfg.add_lone_helmets:
        for k in np.nonzero(~used & (helmets[:, 4] >= cfg.lone_min_conf))[0]:
            body_h = cfg.body_height_helmets * hh[k]
            w = cfg.body_width_helmets * hh[k]
            cx, top = hc[k, 0], helmets[k, 1]
            out.append([cx - w / 2, top, cx + w / 2, top + body_h, helmets[k, 4] * cfg.lone_conf_factor])
            src.append(2)
    return np.array(out, np.float32).reshape(-1, 5), np.array(src, np.int8)
