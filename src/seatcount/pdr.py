"""Pedestrian dead reckoning and endpoint detection (draft §6.2).

Assumes the phone is held screen-up and pointed in the walking direction.
Heading is CCW-positive from +x; the start point is the origin.
Thresholds are relative to each recording's walking intensity, because step amplitude
differs strongly between subjects (0.5-3 m/s^2 in the 2026-09-17 data).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

G = 9.81


@dataclass(frozen=True)
class PDRConfig:
    # Tentative values chosen by inspecting the 2026-09-17 data; to be tuned (draft §6.2).
    initial_heading_rad: float = 0.0  # walking starts toward +x (entrance direction assumed known)
    lowpass_hz: float = 3.0  # step signal low-pass cutoff
    step_min_interval_s: float = 0.3
    step_rel_height: float = 0.4  # step peak >= this x typical peak height of the recording
    step_abs_height: float = 0.3  # ... and >= this [m/s^2]
    step_length_k: float = 0.5  # Weinberg coefficient: L = k * (amax - amin) ** 0.25
    motion_window_s: float = 1.0  # window of the moving std used for the motion state
    motion_rel: float = 0.25  # moving if std > this x walking-level std (95th percentile)
    motion_abs: float = 0.08  # ... and > this [m/s^2]
    stop_min_s: float = 1.0  # no motion for this long after walking started = clear stop
    min_bout_steps: int = (
        3  # walking starts at the first run of this many steps (gaps < stop_min_s)
    )
    estimate_gyro_bias: bool = True


@dataclass
class PDRResult:
    steps: pd.DataFrame  # t, heading_rad, length_m, x, y (origin row first)
    endpoint: tuple[float, float]
    end_step_index: int  # index into steps (excluding origin) of the last step before the stop
    walk_start_s: float
    walk_end_s: float
    stop_start_s: float  # start of the first clear stop (nan if none)
    gyro_bias: float  # rad/s
    signals: pd.DataFrame  # t, acc_v (filtered), yaw_rate, heading_rad, moving


def _sensor_matrix(rec: dict[str, pd.DataFrame]):
    """Resample acc and gravity onto the gyro time base; return t, acc, gravity, gyro (N x 3)."""
    t = rec["gyro"]["t"].to_numpy()
    mats = [
        np.column_stack([np.interp(t, rec[k]["t"], rec[k][c]) for c in ("x", "y", "z")])
        for k in ("acc", "gravity", "gyro")
    ]
    return t, *mats


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True runs."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def _drop_isolated_leading_peaks(peaks: np.ndarray, t: np.ndarray, cfg: PDRConfig) -> np.ndarray:
    """Drop peaks before the first sustained walking bout (e.g. handling when pressing start)."""
    close = np.diff(t[peaks]) < cfg.stop_min_s
    need = cfg.min_bout_steps - 1
    for i in range(len(peaks) - need):
        if close[i : i + need].all():
            return peaks[i:]
    raise ValueError("no sustained walking detected")


def run_pdr(rec: dict[str, pd.DataFrame], cfg: PDRConfig | None = None) -> PDRResult:
    """Estimate a 2-D step trajectory and its endpoint from one recording (draft §6.2)."""
    cfg = cfg or PDRConfig()
    t, acc, grav, gyro = _sensor_matrix(rec)
    fs = (len(t) - 1) / (t[-1] - t[0])
    up = grav / np.linalg.norm(grav, axis=1, keepdims=True)
    yaw_rate = (gyro * up).sum(1)  # rotation about the vertical axis, CCW positive
    b, a = butter(2, cfg.lowpass_hz / (fs / 2))
    acc_v = filtfilt(b, a, (acc * up).sum(1) - G)  # vertical acceleration, up positive

    # Motion state from the moving std, relative to the recording's walking level.
    std = pd.Series(acc_v).rolling(int(cfg.motion_window_s * fs), center=True, min_periods=1)
    std = std.std().fillna(0).to_numpy()
    moving = std > max(cfg.motion_abs, cfg.motion_rel * np.percentile(std, 95))

    # Steps: peaks above a recording-relative height, only while moving.
    cand, _ = find_peaks(acc_v, distance=max(1, int(cfg.step_min_interval_s * fs)))
    cand = cand[moving[cand]]
    if len(cand) == 0:
        raise ValueError("no steps detected")
    thr = max(cfg.step_abs_height, cfg.step_rel_height * np.percentile(acc_v[cand], 75))
    peaks = cand[acc_v[cand] >= thr]
    peaks = _drop_isolated_leading_peaks(peaks, t, cfg)

    # Endpoint: last step before the first motionless run >= stop_min_s after walking started.
    stop_start = np.nan
    end_idx = len(peaks) - 1
    for s, e in _runs(~moving):
        if s > peaks[0] and (t[min(e, len(t) - 1)] - t[s]) >= cfg.stop_min_s:
            stop_start = float(t[s])
            end_idx = int(np.searchsorted(peaks, s) - 1)
            break

    # Gyro bias from the initial motionless period.
    bias = 0.0
    first_motion = int(np.argmax(moving))
    if cfg.estimate_gyro_bias and first_motion > fs * 0.5:
        bias = float(np.mean(yaw_rate[:first_motion]))
    dt = np.diff(t, prepend=t[0])
    heading = cfg.initial_heading_rad + np.cumsum((yaw_rate - bias) * dt)

    # Step length (Weinberg) from filtered acc extrema around each step.
    bounds = np.concatenate([[0], (peaks[:-1] + peaks[1:]) // 2, [len(t)]])
    lengths = np.array(
        [
            cfg.step_length_k * max(acc_v[s:e].max() - acc_v[s:e].min(), 0) ** 0.25
            for s, e in zip(bounds[:-1], bounds[1:], strict=True)
        ]
    )
    h = heading[peaks]
    x = np.concatenate([[0.0], np.cumsum(lengths * np.cos(h))])
    y = np.concatenate([[0.0], np.cumsum(lengths * np.sin(h))])
    steps = pd.DataFrame(
        {
            "t": np.concatenate([[t[0]], t[peaks]]),
            "heading_rad": np.concatenate([[cfg.initial_heading_rad], h]),
            "length_m": np.concatenate([[0.0], lengths]),
            "x": x,
            "y": y,
        }
    )
    signals = pd.DataFrame(
        {
            "t": t,
            "acc_v": acc_v,
            "yaw_rate": yaw_rate - bias,
            "heading_rad": heading,
            "moving": moving,
        }
    )
    return PDRResult(
        steps=steps,
        endpoint=(float(x[end_idx + 1]), float(y[end_idx + 1])),
        end_step_index=end_idx,
        walk_start_s=float(t[peaks[0]]),
        walk_end_s=float(t[peaks[end_idx]]),
        stop_start_s=stop_start,
        gyro_bias=bias,
        signals=signals,
    )
