import numpy as np
import pandas as pd

from seatcount.passage import PassageConfig, judge_passages


def _steps(heading_deg: list[float], seg_m: list[float], step_m: float = 0.6) -> pd.DataFrame:
    """Polyline of straight legs (heading, length), sampled every ``step_m`` at 1 step/0.5 s."""
    pts = [np.zeros(2)]
    for h, L in zip(heading_deg, seg_m, strict=True):
        n = max(1, int(round(L / step_m)))
        u = np.array([np.cos(np.radians(h)), np.sin(np.radians(h))]) * L / n
        pts += [pts[-1] + u * (k + 1) for k in range(n)]
    xy = np.array(pts)
    return pd.DataFrame({"t": np.arange(len(xy)) * 0.5, "x": xy[:, 0], "y": xy[:, 1]})


ANCHORS = pd.DataFrame(
    {"anchor_id": ["L1", "R1"], "direction": ["L", "R"], "x": [2.0, 2.0], "y": [0.0, 3.0]}
)


def test_left_then_right_corner_passed_in_order():
    # east 2 m, north 3 m, east 3 m: left at (2, 0), right at (2, 3)
    p, path = judge_passages(_steps([0, 90, 0], [2, 3, 3]), ANCHORS)
    assert list(p.anchor_id) == ["L1", "R1"]
    assert np.degrees(p.dtheta_rad.iloc[0]) > 60 and np.degrees(p.dtheta_rad.iloc[1]) < -60
    assert {"ax", "ay", "s", "t"} <= set(path.columns)


def test_straight_through_an_anchor_is_not_a_pass():
    p, _ = judge_passages(_steps([0], [6]), ANCHORS)  # passes over L1 without turning
    assert p.empty


def test_turn_away_from_the_anchor_is_not_a_pass():
    # turns left 1.6 m away from R1's circle centre direction: wrong direction for R1
    p, _ = judge_passages(_steps([0, 90, 180], [2, 3, 3]), ANCHORS)
    assert list(p.anchor_id) == ["L1"]


def test_drifted_path_is_corrected_by_the_passed_anchor():
    # PDR heading error: the whole path rotated 15 deg clockwise. Uncorrected, R1's corner is
    # ~0.8 m off; pinning L1 at its turn point removes the rotation, so R1 is hit closely.
    st = _steps([-15, 75, -15], [2, 3, 3])
    corner = st[["x", "y"]].to_numpy()[3:].copy()
    raw_gap = np.min(np.hypot(*(corner - (2.0, 3.0)).T))
    p, _ = judge_passages(st, ANCHORS, PassageConfig())
    assert list(p.anchor_id) == ["L1", "R1"]
    assert raw_gap > 0.7 and p.dmin.iloc[1] < 0.15
