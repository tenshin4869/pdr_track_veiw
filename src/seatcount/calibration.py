"""PDR error calibration walks of 2026-10-22 (data/誤差/), separate from the seat experiment.

Layout (folder names were zipped on macOS and appear as cp932-misread UTF-8; decoded here):
- ``誤差/直進/<L>m/*.zip``: straight walk of L m (2, 4, 6, 8, 10) from the start, then stop.
- ``誤差/角度変化/<folder>/*.zip``: 3 m straight, a 90 deg turn left or right, then 2 m or
  4 m and stop. One folder = one person, one side, one post-turn distance (5 recordings).
The start is the origin and the walk starts toward +x (``PDRConfig.initial_heading_rad``).
Recordings are grouped by folder (F1, F2, ...; anonymised, the damaged names cannot tell
the same person's left and right folders apart reliably); names are never written out.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .pdr import PDRResult

TURN_LEG_M = 3.0  # straight part before the turn


@dataclass(frozen=True)
class PDRErrorModel:
    # Fitted on the calibration walks of 2026-10-22 (scripts/07_pdr_error.py); straight walks
    # are one person only, so the values are tentative.
    sigma0_m: float = 0.036  # straight: sigma(L) = sigma0 + per_m * L (per-axis sd)
    per_m: float = 0.040
    turn_sd_rad: float = 0.0685  # sd of the angle of one turn (3.9 deg), all 40 L-walks


def pdr_sigma(walked_m, after_turn_m, model: PDRErrorModel | None = None):
    """Per-axis sd of a PDR endpoint after walking ``walked_m`` without correction, the last
    ``after_turn_m`` of it after one turn: sqrt(sigma(L)^2 + (turn_sd d)^2 / 2) (the turn only
    moves the point across, so half of it per axis)."""
    m = model or PDRErrorModel()
    straight = m.sigma0_m + m.per_m * np.asarray(walked_m, float)
    turn = m.turn_sd_rad * np.asarray(after_turn_m, float)
    return np.sqrt(straight**2 + turn**2 / 2)


def stop_sigma(pitch_m):
    """sd of the stopping position along the row: anywhere in front of the seat, i.e.
    uniform over one seat pitch -> pitch / sqrt(12)."""
    return np.asarray(pitch_m, float) / np.sqrt(12.0)


@dataclass(frozen=True)
class TurnSplitConfig:
    # A step belongs to the second leg once its heading is this far from the first leg's.
    # Half of the 90 deg turn (tentative, not tuned).
    split_deg: float = 45.0
    n_ref_steps: int = 3  # steps used for the heading of each leg (median)


def _decode(name: str) -> str:
    """Undo the cp932 misreading of UTF-8 names (damaged characters become U+FFFD)."""
    return name.encode("cp932", errors="replace").decode("utf-8", errors="replace")


def calibration_inventory(root: Path) -> pd.DataFrame:
    """All calibration recordings: kind (straight / turn), group (folder, anonymised), length_m
    (straight length or post-turn distance; NaN if the folder name lost it), path."""
    rows = []
    for p in sorted(root.rglob("*.zip")):
        if "__MACOSX" in p.parts:
            continue
        parts = [_decode(x) for x in p.relative_to(root).parts]
        text = "/".join(parts)
        if "直進" in text:
            m = re.search(r"(\d+)m", parts[-2])
            rows.append(dict(kind="straight", group_key=parts[-2], length_m=float(m.group(1))))
        elif "角度変化" in text:
            m = re.search(r"([24])m", parts[-2])
            rows.append(
                dict(
                    kind="turn",
                    group_key=parts[-2],
                    length_m=float(m.group(1)) if m else np.nan,
                )
            )
        else:
            continue
        rows[-1]["path"] = str(p)
    df = pd.DataFrame(rows)
    keys = list(dict.fromkeys(df.group_key))
    df["group"] = df.group_key.map({k: f"F{i + 1}" for i, k in enumerate(keys)})
    return df.drop(columns="group_key")


def _leg_headings(res: PDRResult, cfg: TurnSplitConfig) -> tuple[float, float, int]:
    """Heading of the first leg, of the second leg (medians) and the first second-leg step."""
    h = np.unwrap(res.steps.heading_rad.to_numpy()[1 : res.end_step_index + 2])
    h0 = float(np.median(h[: cfg.n_ref_steps]))
    k = int(np.argmax(np.abs(h - h0) > np.radians(cfg.split_deg)))
    if k == 0:
        raise ValueError("no turn found")
    return h0, float(np.median(h[-cfg.n_ref_steps :])), k


def straight_error(res: PDRResult, length_m: float) -> dict:
    """Endpoint error of a straight walk: along (+x) and across (+y, left) [m]."""
    x, y = res.endpoint
    return dict(
        est_x=x,
        est_y=y,
        along=x - length_m,
        across=y,
        ratio=x / length_m,
        dir_deg=float(np.degrees(np.arctan2(y, x))),
    )


def turn_error(res: PDRResult, after_m: float, cfg: TurnSplitConfig | None = None) -> dict:
    """Endpoint error of an L walk in the frame of the second leg, and the turn-angle error.

    side = +1 left / -1 right (sign of the measured turn). True end = (3, side x after_m).
    along = error along the true second leg, across = error to its left. turn_err_deg =
    measured turn (second-leg minus first-leg heading) minus side x 90 deg.
    """
    cfg = cfg or TurnSplitConfig()
    h0, h1, _ = _leg_headings(res, cfg)
    side = 1 if h1 > h0 else -1
    ex = res.endpoint[0] - TURN_LEG_M
    ey = res.endpoint[1] - side * after_m
    return dict(
        side="left" if side > 0 else "right",
        est_x=res.endpoint[0],
        est_y=res.endpoint[1],
        along=side * ey,  # second leg points to side * (+y)
        across=-ex if side > 0 else ex,  # left of +y is -x; left of -y is +x
        first_leg_deg=float(np.degrees(h0)),
        turn_err_deg=float(np.degrees(h1 - h0) - side * 90.0),
    )
