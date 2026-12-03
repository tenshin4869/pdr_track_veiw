import numpy as np

from seatcount.seats import SeatConfig, assemble, count_peaks


def _line(centres, n=40, sd=0.2, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal((c, 0.0), (sd, 0.1), (n, 2)) for c in centres])


def test_count_peaks_one_and_three():
    assert count_peaks(_line([0.0]))["k"] == 1
    r = count_peaks(_line([0.0, 0.9, 1.8]))
    assert r["k"] == 3
    assert np.allclose(np.sort(r["seats"][:, 0]), [0.0, 0.9, 1.8], atol=0.15)


def test_count_peaks_respects_min_members_and_separation():
    cfg = SeatConfig(min_members=10)
    few = np.vstack([_line([0.0]), _line([1.5], n=6, seed=1)])
    assert count_peaks(few, cfg)["k"] == 1  # second peak has only 6 points
    close = _line([0.0, 0.3], sd=0.05)
    assert count_peaks(close, SeatConfig(min_sep_m=0.5))["k"] == 1


def test_assemble_shares_one_seat_and_keeps_a_route_apart():
    # route A shows seats at 0 and 0.9, route B at 0.9 and 1.8 -> 3 seats
    blocks = {"A": np.array([[0.0, 0.0], [0.9, 0.0]]), "B": np.array([[0.95, 0.05], [1.8, 0.0]])}
    out = assemble(blocks)
    assert out.seat_id.nunique() == 3
    # two seats of one route never merge, even if another route's candidate is near both
    blocks = {"A": np.array([[0.0, 0.0], [0.4, 0.0]]), "B": np.array([[0.2, 0.0]])}
    out = assemble(blocks, SeatConfig(merge_dist_m=0.5))
    a = out[out.route == "A"].seat_id
    assert a.nunique() == 2


def test_spread_counts_recovers_k_from_variance():
    from seatcount.seats import spread_counts

    rng = np.random.default_rng(3)
    pitch, sd = 0.9, 0.4  # seats closer than needed for separate peaks
    pts = {
        "one": rng.normal((0, 0), (sd, 0.1), (400, 2)),
        "three": np.vstack(
            [rng.normal((c, 0), (sd, 0.1), (400, 2)) for c in (0, pitch, 2 * pitch)]
        ),
        "two": np.vstack([rng.normal((c, 5), (sd, 0.1), (400, 2)) for c in (0, pitch)]),
    }
    out = spread_counts(pts, SeatConfig(seat_pitch_m=pitch))
    assert {r: v["k"] for r, v in out.items()} == {"one": 1, "three": 3, "two": 2}


def test_assemble_only_routes_with_the_same_last_anchor():
    blocks = {
        "A": np.array([[0.0, 0.0]]),
        "B": np.array([[0.1, 0.0]]),
        "C": np.array([[0.05, 0.0]]),
    }
    out = assemble(blocks, last_anchor={"A": "R2", "B": "R2", "C": "L3"}).set_index("route")
    assert out.seat_id["A"] == out.seat_id["B"] != out.seat_id["C"]


def test_assemble_hands_shares_one_end_seat():
    from seatcount.seats import assemble_hands

    left = {"seats": np.array([[0.0, 0.0], [0.9, 0.0]])}
    right = {"seats": np.array([[1.0, 0.0], [1.9, 0.0], [2.8, 0.0]])}
    out = assemble_hands({"L": left, "R": right}, share_dist_m=0.5)
    assert out.seat_id.nunique() == 4  # 2 + 3 - 1 shared
    # same side (both blocks extend to the right from the near ends): not hand to hand
    same = {"seats": np.array([[0.1, 0.0], [1.0, 0.0]])}
    assert assemble_hands({"L": left, "S": same}, share_dist_m=0.5).seat_id.nunique() == 4


def _cloud(centre, axis_deg, n=60, along=0.5, across=0.15, seed=0):
    rng = np.random.default_rng(seed)
    u = np.array([np.cos(np.radians(axis_deg)), np.sin(np.radians(axis_deg))])
    v = np.array([-u[1], u[0]])
    return (
        np.asarray(centre)
        + np.outer(rng.normal(0, along, n), u)
        + np.outer(rng.normal(0, across, n), v)
    )


def test_seat_type_counter_row_and_crowded_table():
    from seatcount.seats import block_relations, describe_blocks, furniture_groups

    pts = {
        "c1": _cloud((0.0, 5.0), 0, seed=1),  # counter: two blocks side by side along x
        "c2": _cloud((1.6, 5.0), 5, seed=2),
        "t1": _cloud((6.0, 0.0), 10, seed=3),  # table: three blocks overlapping, mixed axes
        "t2": _cloud((6.2, 0.2), 70, seed=4),
        "t3": _cloud((5.9, 0.3), 130, seed=5),
        "solo": _cloud((0.0, -4.0), 90, seed=6),  # one route alone
    }
    b = describe_blocks(pts)
    rel = block_relations(b).set_index(["route_a", "route_b"]).relation
    assert rel["c1", "c2"] == "row"
    assert rel["t1", "t2"] == "crowded"
    assert rel["c1", "t1"] == "separate"
    g = furniture_groups(b, block_relations(b)).set_index("route")
    assert g.group["c1"] == g.group["c2"] != g.group["t1"]
    assert g.group["t1"] == g.group["t2"] == g.group["t3"]
    assert g.seat_type["c1"] == "counter" and g.seat_type["t2"] == "table"
    assert g.seat_type["solo"] == "counter" and g.group["solo"] not in {
        g.group["c1"],
        g.group["t1"],
    }


def test_blocks_side_by_side_but_not_aligned_are_separate():
    from seatcount.seats import block_relations, describe_blocks

    pts = {
        "a": _cloud((0, 0), 90, seed=1),
        "b": _cloud((1.6, 0), 90, seed=2),
    }  # parallel, side by side
    rel = block_relations(describe_blocks(pts))
    assert rel.relation.iloc[0] == "separate"


def test_spread_along_is_sd_of_projected_points():
    from seatcount.seats import describe_blocks, spread_along

    xy = _cloud((0, 0), 40, seed=7)
    b = describe_blocks({"a": xy}).iloc[0]
    for deg in (0, 30, 90, 135):
        v = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
        assert np.isclose(spread_along(b, v), (xy @ v).std(ddof=1))


def test_long_blocks_lying_across_the_link_are_not_crowded():
    from seatcount.seats import block_relations, describe_blocks

    rng = np.random.default_rng(0)
    # two blocks long along y (sd 0.8) and thin along x (sd 0.2), 1.2 m apart along x:
    # main-axis sd would give 1.2 / 1.6 = 0.75 (crowded); along the link 1.2 / 0.4 = 3
    pts = {k: rng.normal((x, 0), (0.2, 0.8), (400, 2)) for k, x in (("a", 0.0), ("b", 1.2))}
    rel = block_relations(describe_blocks(pts)).iloc[0]
    assert rel.relation == "separate" and rel.ratio > 2


def _seats_line(centres, y, n=400, sd=0.4, seed=0):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal((c, y), (sd, 0.1), (n, 2)) for c in centres])


def test_count_seats_shares_per_seat_type():
    import pandas as pd

    from seatcount.seats import SeatCountConfig, count_seats

    pitch = 0.9
    pts = {
        # counter: A sees seats 0, 0.9; B sees 0.9, 1.8, 2.7 -> 4 seats (seat 0.9 shared)
        "A": _seats_line([0.0, pitch], 5.0, seed=1),
        "B": _seats_line([pitch, 2 * pitch, 3 * pitch], 5.0, seed=2),
        # table: C and D both end at the same single seat -> 1 seat
        "C": _seats_line([0.0], 0.0, seed=3),
        "D": _seats_line([0.0], 0.0, seed=4),
    }
    groups = pd.DataFrame(
        dict(
            route=["A", "B", "C", "D"],
            group=[0, 0, 1, 1],
            seat_type=["counter"] * 2 + ["table"] * 2,
        )
    )
    cfg = SeatCountConfig(pitch_m={"counter": pitch, "table": pitch})
    out = count_seats(pts, groups, cfg)
    per = out.groupby("seat_type").seat_id.nunique()
    assert out.groupby("route").k.first().to_dict() == {"A": 2, "B": 3, "C": 1, "D": 1}
    assert per["counter"] == 4 and per["table"] == 1
    # a table that may not share (factor 0) keeps both routes' seats apart
    no = SeatCountConfig(pitch_m=cfg.pitch_m, share_factor={"counter": 2.0, "table": 0.0})
    assert count_seats(pts, groups, no).query("seat_type == 'table'").seat_id.nunique() == 2


def test_share_distance_unit():
    from seatcount.seats import SeatCountConfig, share_distance

    cfg = SeatCountConfig(share_factor={"counter": 2.0, "table": 1.0})
    assert share_distance("counter", 0.5, cfg) == 1.0
    p = SeatCountConfig(share_unit="pitch", pitch_m={"counter": 0.9, "table": 0.7})
    assert np.isclose(share_distance("table", 0.5, p), p.share_factor["table"] * 0.7)


def test_assemble_log_records_each_decision():
    blocks = {"A": np.array([[0.0, 0.0], [0.4, 0.0]]), "B": np.array([[0.2, 0.0]])}
    log = []
    out = assemble(blocks, SeatConfig(merge_dist_m=0.5), log=log)
    assert [s["result"] for s in log] == ["merged", "same_route"]
    assert out.seat_id.nunique() == 2
    log = []
    assemble({"A": np.array([[0.0, 0.0]]), "B": np.array([[2.0, 0.0]])}, log=log)
    assert [s["result"] for s in log] == ["too_far"]


def test_assemble_hands_share_distance_per_route():
    from seatcount.seats import HandShareConfig, assemble_hands, hand_share_distances

    left = {"seats": np.array([[0.0, 0.0], [0.9, 0.0]])}
    right = {"seats": np.array([[1.5, 0.0], [2.4, 0.0]])}  # ends 0.6 m apart
    res = {"L": left, "R": right}
    cfg = HandShareConfig(pitch_m={"counter": 1.4, "table": 0.8})  # half: 0.7 m / 0.4 m
    d = hand_share_distances({"L": "counter", "R": "counter"}, cfg)
    assert d == {"L": 0.7, "R": 0.7}
    assert assemble_hands(res, d).seat_id.nunique() == 3
    d = hand_share_distances({"L": "table", "R": "table"}, cfg)
    assert assemble_hands(res, d).seat_id.nunique() == 4
    d = hand_share_distances({"L": "counter", "R": "table"}, cfg)  # min -> 0.4 m
    assert assemble_hands(res, d).seat_id.nunique() == 4


def test_pair_share_distance_adds_the_offset_between_routes():
    from seatcount.seats import HandShareConfig, pair_share_distance

    cfg = HandShareConfig(pitch_m={"counter": 1.0, "table": 0.5})
    types = {"A": "counter", "B": "counter", "C": "table"}
    disp = {"A": (6.0, 0.0), "B": (0.0, 0.0), "C": (0.0, 0.0)}
    assert pair_share_distance(types, disp, 0.0, cfg)("A", "B") == 0.5  # = pitch / 2
    assert np.isclose(pair_share_distance(types, disp, 0.25, cfg)("A", "B"), 0.5 * (1.5 + 1.0))
    assert np.isclose(pair_share_distance(types, disp, 0.25, cfg)("B", "C"), 0.25)  # min pitch


def test_midpoint_k_picks_nearest_expected_spread():
    from seatcount.seats import expected_spread, midpoint_k

    sigma, pitch = 0.5, 1.0
    sk = expected_spread([1, 2, 3], sigma, pitch)
    assert np.isclose(sk[0], sigma)
    assert np.isclose(sk[1] ** 2, sigma**2 + pitch**2 * 3 / 12)
    assert midpoint_k(sk[0], sigma, pitch, 3) == 1
    assert midpoint_k((sk[0] + sk[1]) / 2 - 1e-6, sigma, pitch, 3) == 1
    assert midpoint_k((sk[0] + sk[1]) / 2 + 1e-6, sigma, pitch, 3) == 2
    assert midpoint_k(5.0, sigma, pitch, 3) == 3  # capped at max_k


def test_block_candidates_are_centred_and_pitch_apart():
    from seatcount.seats import block_candidates

    c = block_candidates([1.0, 2.0], np.array([1.0, 0.0]), 3, 0.5)
    assert np.allclose(c, [[0.5, 2.0], [1.0, 2.0], [1.5, 2.0]])
    assert np.allclose(block_candidates([1.0, 2.0], np.array([0.0, 1.0]), 1, 0.5), [[1.0, 2.0]])


def test_fit_grid_clouds_recovers_row_position_and_shares():
    from seatcount.seats import fit_grid_clouds

    rng = np.random.default_rng(0)
    sigma, pitch = 0.3, 1.0
    x = np.concatenate([rng.normal(2.0, sigma, 300), rng.normal(3.0, sigma, 100)])
    _, centres, shares = fit_grid_clouds(x, 2, sigma, pitch)
    assert np.allclose(centres, [2.0, 3.0], atol=0.05)
    assert np.allclose(shares, [0.75, 0.25], atol=0.05)


def test_grid_k_counts_separated_seats_and_keeps_one_seat():
    from seatcount.seats import grid_k

    rng = np.random.default_rng(1)
    sigma, pitch = 0.5745, 1.12
    one = rng.normal(0.0, sigma, 60)
    three = np.concatenate([rng.normal(c, sigma, 40) for c in (-pitch, 0.0, pitch)])
    assert grid_k(one, sigma, pitch, 3)["k"] == 1
    res = grid_k(three, sigma, pitch, 3)
    assert res["k"] == 3
    assert len(res["centres"]) == 3 and np.isclose(res["shares"].sum(), 1.0)
