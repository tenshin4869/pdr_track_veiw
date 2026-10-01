import numpy as np
import pandas as pd
import pytest

from seatcount.pdr import G, run_pdr

FS = 100.0


def _recording(segments, handling_bump_at=None):
    """Synthetic screen-up recording. segments: list of (duration_s, walking, yaw_rate)."""
    t, acc_z, yaw = [], [], []
    t0 = 0.0
    for dur, walking, w in segments:
        tt = t0 + np.arange(int(dur * FS)) / FS
        t.append(tt)
        acc_z.append(2.0 * np.sin(2 * np.pi * 2.0 * (tt - t0)) if walking else np.zeros_like(tt))
        yaw.append(np.full_like(tt, w))
        t0 = tt[-1] + 1 / FS
    t, acc_z, yaw = map(np.concatenate, (t, acc_z, yaw))
    if handling_bump_at is not None:  # one isolated bump, e.g. pressing the start button
        acc_z += 2.5 * np.exp(-(((t - handling_bump_at) / 0.05) ** 2))
    zeros = np.zeros_like(t)

    def frame(x, y, z):
        return pd.DataFrame({"t": t, "x": x, "y": y, "z": z})

    return {
        "acc": frame(zeros, zeros, acc_z + G),
        "gravity": frame(zeros, zeros, np.full_like(t, G)),
        "gyro": frame(zeros, zeros, yaw),
    }


def test_straight_walk_goes_along_plus_x_and_stops():
    res = run_pdr(_recording([(2, False, 0), (4, True, 0), (3, False, 0)]))
    ex, ey = res.endpoint
    assert ex > 2 and abs(ey) < 1e-6
    assert 5.5 < res.walk_end_s < 6.1  # last step before the final static period
    assert not np.isnan(res.stop_start_s)


def test_left_turn_is_positive_heading():
    # Walk 2 s straight, turn left 90 deg over 1 s while walking, walk 2 s, then stop.
    rec = _recording(
        [(2, False, 0), (2, True, 0), (1, True, np.pi / 2), (2, True, 0), (3, False, 0)]
    )
    res = run_pdr(rec)
    final_heading = res.steps.heading_rad.iloc[res.end_step_index + 1]
    assert final_heading == pytest.approx(np.pi / 2, abs=0.05)
    assert res.endpoint[1] > 1  # ended up toward +y


def test_gyro_bias_from_initial_static_is_removed():
    rec = _recording([(2, False, 0), (4, True, 0), (3, False, 0)])
    rec["gyro"]["z"] += 0.02  # constant bias
    res = run_pdr(rec)
    assert res.gyro_bias == pytest.approx(0.02, abs=1e-3)
    assert abs(res.endpoint[1]) < 0.05


def test_isolated_start_bump_is_not_taken_as_walking_start():
    rec = _recording([(3, False, 0), (4, True, 0), (3, False, 0)], handling_bump_at=0.3)
    res = run_pdr(rec)
    assert res.walk_start_s > 2.9
    assert res.endpoint[0] > 2  # not stuck at the origin


def _add_mag(rec, heading):
    """Earth field (north = world +y, 30 uT horizontal, 35 uT down) seen by a screen-up phone."""
    psi = -heading  # world -> device rotation about the vertical axis
    bx, by = 0.0, 30.0
    rec["mag"] = pd.DataFrame(
        {
            "t": rec["gyro"]["t"],
            "x": bx * np.cos(psi) - by * np.sin(psi),
            "y": bx * np.sin(psi) + by * np.cos(psi),
            "z": np.full(len(heading), -35.0),
        }
    )
    return rec


def test_magnetic_heading_follows_left_turn():
    from seatcount.pdr import magnetic_heading

    theta = np.linspace(0, np.pi / 2, 50)
    rec = _add_mag(_recording([(0.5, False, 0)]), theta)
    m = rec["mag"][["x", "y", "z"]].to_numpy()[:50]
    up = np.tile([0.0, 0.0, 1.0], (50, 1))
    psi = np.unwrap(magnetic_heading(m, up))
    assert psi[-1] - psi[0] == pytest.approx(np.pi / 2, abs=1e-6)


def test_fused_heading_corrects_gyro_drift():
    from seatcount.pdr import PDRConfig

    rec = _recording(
        [(2, False, 0), (2, True, 0), (1, True, np.pi / 2), (4, True, 0), (3, False, 0)]
    )
    true_heading = np.cumsum(rec["gyro"]["z"].to_numpy() / FS)
    rec = _add_mag(rec, true_heading)
    walking = rec["acc"]["z"].to_numpy() != G
    rec["gyro"]["z"] += np.where(np.cumsum(walking) > 0, 0.05, 0.0)  # drift starting with walk
    gyro = run_pdr(rec, PDRConfig(heading_mode="gyro"))
    fused = run_pdr(rec, PDRConfig(heading_mode="fused"))

    def end_err(res):
        return abs(res.steps.heading_rad.iloc[res.end_step_index + 1] - np.pi / 2)

    assert end_err(fused) < 0.5 * end_err(gyro)


def test_in_place_turn_before_walking_is_flagged():
    from seatcount.pdr import has_valid_start

    ok = run_pdr(_recording([(2, False, 0), (4, True, 0), (3, False, 0)]))
    assert has_valid_start(ok)
    # stand still, turn 90 deg left in place (no steps), stand, then walk
    rec = _recording(
        [(1, False, 0), (1, False, np.pi / 2), (1, False, 0), (4, True, 0), (3, False, 0)]
    )
    bad = run_pdr(rec)
    assert np.degrees(bad.pre_walk_rotation_rad) == pytest.approx(90, abs=3)
    assert not has_valid_start(bad)
