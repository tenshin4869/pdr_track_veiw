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
            rows.append(
                dict(
                    trial_id=i, t_mid=float(k + 1), x=z.real, y=z.imag, direction=d, s=2.0 * (k + 1)
                )
            )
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


def test_split_by_walked_distance_only_when_position_cannot_split():
    """Corners in a row (points spread evenly over 3 m, no valley in position), the far half
    reached after 3 m more walking: position cannot split (spread out), the walked distance can."""
    from seatcount.anchors import split_cluster

    rng = np.random.default_rng(0)
    n = 140
    x = rng.uniform(0, 3, n)
    xy = np.column_stack([x, rng.normal(0, 0.2, n)])
    tids = np.arange(n).astype(str)
    walked = 3 + 3 * (x > 1.5) + rng.normal(0, 0.4, n)
    assert len(split_cluster(xy, tids, SPLIT_CFG)[0]) == 1
    parts, log = split_cluster(xy, tids, SPLIT_CFG, walked=walked)
    assert len(parts) == 2
    assert [e["axis"] for e in log if e["split"]] == ["walked"]


def test_position_split_is_not_overridden_by_walked_distance():
    """Position splits a 2.4 m pair (80 / 60). The walked distance would cut 95 / 45 with a
    larger BIC difference (15 people reached the far corner by a short way); position first
    keeps the position split, the larger-BIC rule does not."""
    from dataclasses import replace

    from seatcount.anchors import split_cluster

    rng = np.random.default_rng(1)
    xy, tids = _blobs([(0, 0, 0.35, 0.35, 80), (2.4, 0.3, 0.35, 0.35, 60)])
    walked = np.concatenate([rng.normal(3, 0.3, 95), rng.normal(9, 0.3, 45)])
    parts, log = split_cluster(xy, tids, SPLIT_CFG, walked=walked)
    assert sorted(len(p) for p in parts) == [60, 80]
    assert not any(e["axis"] == "walked" and e["n"] == len(xy) for e in log)
    parts_bic, _ = split_cluster(
        xy, tids, replace(SPLIT_CFG, split_walked_rule="max_bic"), walked=walked
    )
    assert sorted(len(p) for p in parts_bic) != [60, 80]


def test_compact_cluster_is_not_split_by_walked_distance():
    """One place (compact) reached by two path lengths: not split, since an anchor is a place."""
    from dataclasses import replace

    from seatcount.anchors import split_cluster

    rng = np.random.default_rng(2)
    xy, tids = _blobs([(0, 0, 0.3, 0.3, 140)])
    walked = np.concatenate([rng.normal(3, 0.3, 80), rng.normal(6, 0.3, 60)])
    parts, log = split_cluster(xy, tids, SPLIT_CFG, walked=walked)
    assert len(parts) == 1
    assert [e["axis"] for e in log] == ["position"]
    loose = replace(SPLIT_CFG, split_walked_only_spread=False)
    assert len(split_cluster(xy, tids, loose, walked=walked)[0]) == 2


def test_walked_since_anchor():
    from seatcount.anchors import _walked_since_anchor

    turns = pd.DataFrame(
        dict(trial_id=["a", "a", "a", "b"], t_mid=[1.0, 2.0, 3.0, 1.0], s=[2.0, 5.0, 9.0, 4.0])
    )
    out = _walked_since_anchor(turns, np.array(["L1", "", "R1", ""], dtype=object))
    assert out.tolist() == [2.0, 3.0, 7.0, 4.0]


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


def test_hdbscan_keeps_a_sparse_corner_that_dbscan_drops():
    from seatcount.anchors import _cluster

    rng = np.random.default_rng(3)
    dense = rng.normal((1.0, 0.0), 0.15, (40, 2))  # early corner: tight
    sparse = rng.normal((4.0, 2.0), 0.6, (40, 2))  # late corner: spread by PDR drift
    xy = np.vstack([dense, sparse])
    turns = pd.DataFrame(dict(trial_id=np.r_[np.arange(40), np.arange(40)], direction="R"))
    base = AnchorConfig(split=False)
    db, _ = _cluster(turns, xy, base)
    hdb, _ = _cluster(turns, xy, AnchorConfig(split=False, cluster_method="hdbscan"))
    assert len(db) == 1  # eps 0.5 m is too small for the spread corner
    assert len(hdb) == 2
    assert np.allclose(hdb.sort_values("x")[["x", "y"]].to_numpy(), [[1, 0], [4, 2]], atol=0.3)
