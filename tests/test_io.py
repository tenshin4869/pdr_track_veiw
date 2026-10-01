import zipfile

import pytest

from seatcount.io import build_inventory, load_recording

ACC_CSV = '"Time (s)","X (m/s^2)","Y (m/s^2)","Z (m/s^2)"\n0.0,0.1,0.2,9.8\n0.01,0.1,0.2,9.7\n'
ORI_CSV = (
    '"Time (s)","w","x","y","z","Direct (°)","Yaw (°)","Pitch (°)","Roll (°)"\n'
    "0.0,1,0,0,0,0,0,0,0\n"
)


def _zip(path, content=ACC_CSV):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("Accelerometer.csv", content)
        z.writestr("Orientation.csv", ORI_CSV)
        z.writestr("Location.csv", "should,not,be,read\n")


def _name(minute):
    return f"rec 2026-09-17 08-{minute:02d}-00.zip"


def test_inventory_parses_labels_and_excludes(tmp_path):
    _zip(tmp_path / "001" / "1-3" / _name(1))
    _zip(tmp_path / "001" / "2-9" / _name(2), ACC_CSV + "0.02,0,0,0\n")
    _zip(tmp_path / "009" / "1-1" / _name(3))  # excluded subject
    _zip(tmp_path / "001" / "__MACOSX" / "1-1" / _name(4))  # macOS metadata
    df = build_inventory(tmp_path)
    assert list(df["subject"]) == ["001", "001"]
    r1, r2 = df.to_dict("records")
    assert (r1["environment"], r1["route"], r1["seat"], r1["alternate_route"]) == (1, 3, 3, False)
    assert (r2["environment"], r2["route"], r2["seat"], r2["alternate_route"]) == (2, 9, 8, True)


def test_subject006_environment_from_time_order(tmp_path):
    # Route 2 split over two folders, one with a full-width-space prefix (as in the real data).
    for i in range(10):
        folder = "　実験-2" if i % 2 else "実験-2"
        _zip(tmp_path / "006" / "x" / folder / _name(i), ACC_CSV + f"0.0{i},0,0,{i}\n")
    df = build_inventory(tmp_path).sort_values("recorded_at")
    assert list(df["environment"]) == [1] * 5 + [2] * 5
    assert set(df["route"]) == {2}


def test_subject006_wrong_group_size_raises(tmp_path):
    _zip(tmp_path / "006" / "x" / "実験-1" / _name(0))
    with pytest.raises(ValueError, match="expected 10"):
        build_inventory(tmp_path)


def test_load_recording_standardizes_columns_and_skips_gps(tmp_path):
    p = tmp_path / "a.zip"
    _zip(p)
    rec = load_recording(p)
    assert set(rec) == {"acc", "orientation"}
    assert list(rec["acc"].columns) == ["t", "x", "y", "z"]
    assert list(rec["orientation"].columns) == ["t", "w", "x", "y", "z"]


def test_select_routes_modes():
    import pandas as pd

    from seatcount.experiment import select_routes

    rows = []
    for env in (1, 2):
        for subj in ("001", "002", "003"):
            for route in (1, 8, 9):
                for k in range(5):
                    rows.append(
                        dict(
                            trial_id=f"{subj}_{env}_{route}_{k}",
                            subject=subj,
                            environment=env,
                            route=route,
                        )
                    )
    inv = pd.DataFrame(rows)
    r8 = select_routes(inv, "route8")
    assert set(r8.route) == {1, 8} and len(r8) == 60
    r9 = select_routes(inv, "route9")
    assert set(r9.route) == {1, 9}
    half = select_routes(inv, "half", seed=0)
    for env in (1, 2):
        h = half[half.environment == env]
        assert (h.route == 8).sum() == 8 and (h.route == 9).sum() == 7  # 15 seat-8 trials
        assert h[h.route.isin([8, 9])].subject.value_counts().min() >= 4  # spread over subjects
    assert half.equals(select_routes(inv, "half", seed=0))  # reproducible
