import pandas as pd
import pytest

from seatcount.sequences import (
    ClassifyConfig,
    RepresentativeConfig,
    classify,
    extract_representatives,
    one_edit,
    weighted_edit_distance,
)


def test_one_edit():
    assert one_edit(("R1", "L1", "R3"), ("R1", "L1")) == "del"
    assert one_edit(("R1", "L1"), ("R1", "L1", "R3")) == "ins"
    assert one_edit(("R1", "L1"), ("R1", "R3")) == "sub"
    assert one_edit(("R1", "L1"), ("L1", "R1")) is None


@pytest.mark.parametrize("n_child, rep", [(30, True), (5, False)])
def test_draft_example_poisson(n_child, rep):
    """Draft §6.5: R1 L1 R3 x100, 5 % miss -> about 5 copies of R1 L1 expected by error."""
    seqs = [("R1", "L1", "R3")] * 100 + [("R1", "L1")] * n_child
    r = extract_representatives(seqs, RepresentativeConfig(p_del=0.05)).set_index("seq")
    assert r.representative[("R1", "L1", "R3")]
    assert r.mu[("R1", "L1")] == pytest.approx(5.0)
    assert r.representative[("R1", "L1")] == rep


def test_parentless_sequence_needs_n_min():
    seqs = [("R1",)] * 50 + [("L1", "R3", "R4")] * 12 + [("L1", "R4", "R3")] * 4
    r = extract_representatives(seqs, RepresentativeConfig(n_min=10)).set_index("seq")
    assert r.representative[("L1", "R3", "R4")] and not r.representative[("L1", "R4", "R3")]


def test_weighted_edit_distance_costs():
    cfg = ClassifyConfig()
    assert weighted_edit_distance(("R1", "L1"), ("R1", "L1"), cfg) == 0
    assert weighted_edit_distance(("R1", "L1", "R3"), ("R1", "L1"), cfg) == cfg.c_del
    assert weighted_edit_distance(("R1",), ("R1", "L1"), cfg) == cfg.c_ins
    # same direction, different anchor: no substitution, delete + insert
    assert weighted_edit_distance(("R3",), ("R4",), cfg) == cfg.c_del + cfg.c_ins
    # left <-> right: substitution if cheaper than delete + insert
    lr = min(cfg.c_sub_lr, cfg.c_del + cfg.c_ins)
    assert weighted_edit_distance(("R1",), ("L1",), cfg) == lr


def test_terminal_length_separates_prefix_classes():
    """A = R1 L1 stops soon; B = R1 L1 R3 walks on. B with R3 missed must not go to A."""
    rows = [dict(trial_id=f"a{i}", seq=("R1", "L1"), term_m=1.0 + 0.1 * (i % 3)) for i in range(10)]
    rows += [dict(trial_id=f"b{i}", seq=("R1", "L1", "R3"), term_m=1.0) for i in range(10)]
    rows += [dict(trial_id="b_missed", seq=("R1", "L1"), term_m=5.0)]
    out = classify(pd.DataFrame(rows), [("R1", "L1"), ("R1", "L1", "R3")]).set_index("trial_id")
    assert out.cls["a0"] == ("R1", "L1")
    assert out.cls["b_missed"] is None and "終端長" in out.fail["b_missed"]
