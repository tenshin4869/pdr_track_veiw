import numpy as np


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
