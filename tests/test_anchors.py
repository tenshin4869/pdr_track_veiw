import numpy as np
import pandas as pd

from seatcount.anchors import AnchorConfig, detect_turns, extract_anchors

FS = 100.0


def _walk(headings_deg, durations_s):
    """Piecewise-linear heading profile; positions integrated at 1 m/s."""
    t = np.arange(0, sum(durations_s), 1 / FS)
    knots_t = np.concatenate([[0], np.cumsum(durations_s)])
    h = np.radians(np.interp(t, knots_t, headings_deg))
    x = np.cumsum(np.cos(h)) / FS
    y = np.cumsum(np.sin(h)) / FS
    return pd.DataFrame({"t": t, "heading_rad": h}), pd.DataFrame({"t": t, "x": x, "y": y})


def test_left_then_right_turn():
    # straight 2 s, left 90 deg over 1 s, straight 2 s, right 90 deg over 1 s, straight 2 s
    sig, steps = _walk([0, 0, 90, 90, 0, 0], [2, 1, 2, 1, 2])
    turns = detect_turns(sig, steps, 0, 8)
    assert list(turns.direction) == ["L", "R"]
    assert np.degrees(turns.dtheta_rad.iloc[0]) > 75
    # turn point = halfway through the first turn (t = 2.5 s): x ~ 2 + 0.45, y ~ 0.2
    assert abs(turns.t_mid.iloc[0] - 2.5) < 0.15
    assert abs(turns.x.iloc[0] - 2.45) < 0.2


def test_small_heading_wobble_is_not_a_turn():
    # fast (> rate threshold) but small (15 deg < min_turn) heading swings
    sig, steps = _walk([0, 0, 15, 0, 15, 0, 0], [2, 0.5, 0.5, 0.5, 0.5, 2])
    assert detect_turns(sig, steps, 0, 6).empty


def test_turns_outside_walking_window_ignored():
    sig, steps = _walk([0, 0, 90, 90], [2, 1, 3])
    assert detect_turns(sig, steps, 4, 6).empty


def test_extract_anchors_per_direction_and_min_trajectories():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(30):  # 30 trajectories turn left near (1, 0) and right near (3, 2)
        rows.append(dict(trial_id=i, direction="L", x=1 + rng.normal(0, 0.1), y=rng.normal(0, 0.1)))
        rows.append(
            dict(trial_id=i, direction="R", x=3 + rng.normal(0, 0.1), y=2 + rng.normal(0, 0.1))
        )
    for i in range(5):  # a rare left turn elsewhere: too few trajectories for an anchor
        rows.append(dict(trial_id=100 + i, direction="L", x=5.0, y=5.0))
    turns = pd.DataFrame(rows)
    anchors, labels = extract_anchors(
        turns, AnchorConfig(eps_m=0.3, min_samples=5, min_trajectories=20)
    )
    assert sorted(anchors.anchor_id) == ["L1", "R1"]
    l1 = anchors.set_index("anchor_id").loc["L1"]
    assert abs(l1.x - 1) < 0.1 and abs(l1.y) < 0.1
    assert (labels[turns.x.to_numpy() == 5.0] == "").all()
