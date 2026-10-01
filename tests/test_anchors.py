import numpy as np
import pandas as pd
import pytest

from seatcount.anchors import AnchorConfig, TurnConfig, detect_turns, extract_anchors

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


def test_align_points_translation_and_similarity():
    from seatcount.anchors import align_points

    pins = [(1.0, complex(2, 0), complex(2, 1))]  # raw (2,0) should be at (2,1)
    xy = np.array([[1.0, 0.0], [3.0, 0.0]])
    t = np.array([0.5, 1.5])
    tr = align_points(t, xy, pins, AnchorConfig(transform="translation"))
    assert np.allclose(tr, [[1.0, 0.0], [3.0, 1.0]])  # before pin: origin segment; after: shifted
    sim = align_points(
        t, xy, pins, AnchorConfig(transform="similarity", max_rot_deg=90, scale_range=(0.5, 2.0))
    )
    # first segment maps (0,0)->(2,0) onto (0,0)->(2,1): point (1,0) -> (1, 0.5)
    assert np.allclose(sim[0], [1.0, 0.5])
    # after the pin the same rotation/scale continues from (2,1)
    assert np.allclose(sim[1], [3.0, 1.5])


def _distorted_turns(n=60, seed=0):
    """Trajectories through true turns L(1,0), R(1,2), L(3,2) with per-trajectory similarity
    distortion (scale 0.8-1.25, rotation +-12 deg), so later turns drift apart."""
    rng = np.random.default_rng(seed)
    true = [("L", 1 + 0j), ("R", 1 + 2j), ("L", 3 + 2j)]
    rows = []
    for i in range(n):
        a = rng.uniform(0.8, 1.25) * np.exp(1j * np.radians(rng.uniform(-12, 12)))
        for k, (d, p) in enumerate(true):
            z = p * a + complex(*rng.normal(0, 0.05, 2))
            rows.append(dict(trial_id=i, t_mid=float(k + 1), x=z.real, y=z.imag, direction=d))
    return pd.DataFrame(rows)


def test_reanchoring_recovers_drifted_anchor():
    from seatcount.anchors import extract_anchors_reanchored

    turns = _distorted_turns()
    cfg = AnchorConfig(eps_m=0.15, min_samples=5, min_trajectories=30)
    single, _ = extract_anchors(turns, cfg)
    assert len(single) < 3  # the far turn is too scattered for one pass
    anchors, out = extract_anchors_reanchored(turns, cfg)
    assert sorted(anchors.anchor_id) == ["L1", "L2", "R1"]
    l2 = anchors.set_index("anchor_id").loc["L2"]
    assert abs(l2.x - 3) < 0.3 and abs(l2.y - 2) < 0.3
    assert (out.anchor_id != "").mean() > 0.9


def test_loo_centroid_accuracy():
    from seatcount.experiment import loo_centroid_accuracy

    xy = np.array([[0, 0], [0, 0.1], [0, -0.1], [5, 0], [5, 0.1], [5, -0.1], [0.2, 0]])
    y = np.array([1, 1, 1, 2, 2, 2, 2])  # last point labelled 2 but lies in cluster 1
    assert loo_centroid_accuracy(xy, y) == pytest.approx(6 / 7)


def _blobs(specs, seed=0):
    """specs: list of (centre_x, centre_y, sd_x, sd_y, n); one trajectory per point."""
    rng = np.random.default_rng(seed)
    xy = np.vstack([rng.normal((cx, cy), (sx, sy), (n, 2)) for cx, cy, sx, sy, n in specs])
    return xy, np.arange(len(xy)).astype(str)


SPLIT_CFG = AnchorConfig(split=True, min_trajectories=20)


@pytest.mark.parametrize(
    "specs, n_parts",
    [
        ([(0, 0, 0.35, 0.35, 150)], 1),  # one corner
        ([(0, 0, 0.6, 0.25, 150)], 1),  # one elongated (unimodal) corner
        ([(0, 0, 0.3, 0.3, 100), (0.5, 0, 0.3, 0.3, 60)], 1),  # too close to resolve
        ([(0, 0, 0.3, 0.3, 100), (1.2, 0, 0.3, 0.3, 10)], 1),  # second corner too rare
        ([(0, 0, 0.3, 0.3, 100), (1.2, 0, 0.35, 0.35, 40)], 2),  # two corners 1.2 m apart
        ([(0, 0, 0.35, 0.35, 80), (2.4, 0.3, 0.35, 0.35, 60)], 2),  # 2 m real (x1.2 PDR)
        ([(0, 0, 0.3, 0.3, 60), (1.3, 0, 0.3, 0.3, 60), (2.6, 0, 0.3, 0.3, 60)], 3),  # three
    ],
)
def test_split_cluster_cases(specs, n_parts):
    from seatcount.anchors import split_cluster

    xy, tids = _blobs(specs)
    parts, _ = split_cluster(xy, tids, SPLIT_CFG)
    assert len(parts) == n_parts
    assert sorted(np.concatenate(parts)) == list(range(len(xy)))


def test_split_cluster_false_positive_rate_is_low():
    """One-peaked clusters (normal and heavy-tailed PDR errors) must almost never be split."""
    from seatcount.anchors import split_cluster

    rng = np.random.default_rng(0)
    splits = 0
    for _ in range(60):
        for xy in (rng.normal(0, (0.4, 0.3), (120, 2)), rng.standard_t(3, (120, 2)) * (0.3, 0.22)):
            splits += len(split_cluster(xy, np.arange(len(xy)).astype(str), SPLIT_CFG)[0]) > 1
    assert splits <= 2  # of 120 clusters


def test_long_turn_is_split_at_rate_valleys():
    # right 90 deg in 1 s, slows to 20 deg over 0.6 s (still above the 20 deg/s threshold),
    # right 90 deg again in 1 s: one run of -200 deg without splitting, two corners with it
    sig, steps = _walk([0, 0, -90, -110, -200, -200], [2, 1, 0.6, 1, 2])

    whole = detect_turns(sig, steps, 0, 7, TurnConfig(split_at_valleys=False))
    assert len(whole) == 1 and np.degrees(whole.dtheta_rad.iloc[0]) < -150
    parts = detect_turns(sig, steps, 0, 7, TurnConfig(split_at_valleys=True))
    assert list(parts.direction) == ["R", "R"]
    assert (np.degrees(parts.dtheta_rad) < -60).all()
    assert parts.t_mid.iloc[0] < 3.6 < parts.t_mid.iloc[1]


def test_brief_slowdown_inside_one_turn_is_not_split():
    # one right turn of 90 deg with a 0.2 s slowdown in the middle: valleys too close
    sig, steps = _walk([0, 0, -45, -50, -90, -90], [2, 0.5, 0.2, 0.5, 2])
    turns = detect_turns(sig, steps, 0, 5.2, TurnConfig(split_at_valleys=True))
    assert len(turns) == 1 and np.degrees(turns.dtheta_rad.iloc[0]) < -60


def _seq_turns(groups, seed=0):
    """groups: list of (n, [(direction, walked_s, x, y), ...]); one trajectory per row of n."""
    rng = np.random.default_rng(seed)
    rows, k = [], 0
    for n, seq in groups:
        for _ in range(n):
            for j, (d, s, x, y) in enumerate(seq):
                rows.append(
                    dict(
                        trial_id=f"t{k}",
                        t_mid=float(j + 1),
                        direction=d,
                        s=s + rng.normal(0, 0.15),
                        x=x + rng.normal(0, 0.15),
                        y=y + rng.normal(0, 0.15),
                    )
                )
            k += 1
    return pd.DataFrame(rows)


SEQ_CFG = AnchorConfig(min_samples=10, min_trajectories=20)


def test_sequential_separates_corners_by_walked_distance():
    from seatcount.anchors import extract_anchors_sequential

    # everyone turns left 2 m after the entrance; then half turn right 3 m later, half 6 m later
    turns = _seq_turns(
        [(30, [("L", 2, 2, 0), ("R", 5, 2, 3)]), (30, [("L", 2, 2, 0), ("R", 8, 2, 6)])]
    )
    anchors, out = extract_anchors_sequential(turns, SEQ_CFG)
    a = anchors.set_index("anchor_id")
    assert sorted(anchors.anchor_id) == ["L1", "R1", "R2"]
    assert a.loc["L1", "context"] == "入口"
    assert a.loc["R1", "context"] == "L1" and a.loc["R2", "context"] == "L1"
    assert abs(a.loc["R1", "d_median"] - 3) < 0.3 and abs(a.loc["R2", "d_median"] - 6) < 0.3
    # the distance window cuts the tails of the spread, so a few turns stay unassigned
    assert (out.anchor_id != "").mean() > 0.9


def test_sequential_tolerance_grows_with_distance():
    from seatcount.anchors import _distance_tolerance, extract_anchors_sequential

    cfg = SEQ_CFG
    assert _distance_tolerance(np.array([1.0]), cfg)[0] == pytest.approx(0.3)  # minimum
    assert _distance_tolerance(np.array([6.0]), cfg)[0] == pytest.approx(0.9)  # 15 %
    # corners 2.0 m and 3.0 m after the entrance: separate anchors
    near = _seq_turns([(30, [("R", 2, 0, 2)]), (30, [("R", 3, 0, 3)])])
    a_near, _ = extract_anchors_sequential(near, cfg)
    assert len(a_near) == 2
    # one corner 6 m away with +-0.6 m spread of walked distance: one anchor
    rng = np.random.default_rng(1)
    far = _seq_turns([(40, [("R", 6, 0, 6)])])
    far["s"] = 6 + rng.uniform(-0.6, 0.6, len(far))
    a_far, out = extract_anchors_sequential(far, cfg)
    assert len(a_far) == 1 and (out.anchor_id != "").mean() > 0.95


def test_sequential_ignores_turns_within_the_last_step():
    from seatcount.anchors import extract_anchors_sequential

    turns = _seq_turns([(40, [("L", 2, 2, 0), ("R", 5, 2, 3), ("R", 5.8, 2.3, 3.1)])])
    # the last right turn happens 0.3 m before the endpoint, steps are 0.6 m: seating motion
    turns["step_len"] = 0.6
    turns["remain_start"] = np.where(turns.t_mid == 3, 0.3, 2.0)
    anchors, out = extract_anchors_sequential(turns, SEQ_CFG)
    assert sorted(anchors.anchor_id) == ["L1", "R1"]
    assert (out[out.t_mid == 3].anchor_id == "").all()


def test_sequential_tails_of_a_large_corner_stay_in_it():
    from seatcount.anchors import extract_anchors_sequential

    rng = np.random.default_rng(2)
    turns = _seq_turns([(300, [("L", 2, 2, 0)])])
    turns["s"] = 2 + rng.normal(0, 0.4, len(turns))  # wide spread: tails beyond the window
    anchors, out = extract_anchors_sequential(turns, AnchorConfig(min_samples=15))
    assert len(anchors) == 1 and (out.anchor_id != "").mean() > 0.95
