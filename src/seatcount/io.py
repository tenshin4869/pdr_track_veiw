"""Discover and load phyphox recordings of the 2026-09-17 experiment.

Folder layout: ``<data_dir>/<subject>/.../<folder>/<name> YYYY-MM-DD HH-MM-SS.zip``
- Usually ``<folder>`` is ``<env>-<route>`` (e.g. ``1-3``).
- Subject 006 folders only end in ``-<route>``; per route, the 5 earliest recordings are
  environment 1 and the 5 latest are environment 2.
- Route 9 is an alternate route to seat 8.
"""

import hashlib
import re
import zipfile
from pathlib import Path

import pandas as pd

EXCLUDED_SUBJECTS = {"009"}  # user instruction: poor trajectory quality, to be re-recorded
ALTERNATE_ROUTE = 9  # route 9 = alternate route to seat 8

# phyphox CSV name -> short key. Location.csv (GPS) is deliberately never read (privacy).
SENSOR_FILES = {
    "Accelerometer.csv": "acc",
    "Linear Accelerometer.csv": "linacc",
    "Gravity.csv": "gravity",
    "Gyroscope.csv": "gyro",
    "Magnetometer.csv": "mag",
    "Orientation.csv": "orientation",
}

_TIMESTAMP = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}-\d{2}-\d{2})")


def _iter_zips(data_dir: Path):
    for f in sorted(data_dir.rglob("*.zip")):
        rel = f.relative_to(data_dir).parts
        if "__MACOSX" in rel or f.name.startswith("._"):
            continue
        yield f, rel[0]


def build_inventory(data_dir: Path, with_hash: bool = True) -> pd.DataFrame:
    """List all usable recordings with labels (subject, environment, route, seat).

    Subjects in ``EXCLUDED_SUBJECTS`` are skipped. Raises ``ValueError`` on unparsable
    folder names or an unexpected subject-006 group size.
    """
    rows = []
    for f, subject in _iter_zips(data_dir):
        if subject in EXCLUDED_SUBJECTS:
            continue
        folder = f.parent.name.strip().strip("　")
        ts = _TIMESTAMP.search(f.name)
        if ts is None:
            raise ValueError(f"no timestamp in file name: {f}")
        m = re.fullmatch(r"([12])-([1-9])", folder)
        if m:
            env, route = int(m.group(1)), int(m.group(2))
        else:
            m = re.search(r"-([1-9])$", folder)
            if m is None:
                raise ValueError(f"cannot read route from folder name: {f.parent}")
            env, route = 0, int(m.group(1))  # environment resolved below (subject 006)
        rows.append(
            dict(
                subject=subject, environment=env, route=route, recorded_at=ts.group(1), path=str(f)
            )
        )
    df = pd.DataFrame(rows)
    df = _resolve_environment_by_order(df)
    df["seat"] = df["route"].clip(upper=8)
    df["alternate_route"] = df["route"] == ALTERNATE_ROUTE
    if with_hash:
        df["sha256"] = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in df["path"]]
        df["trial_id"] = [
            f"{r.subject}_{r.environment}_{r.route}_{r.sha256[:12]}" for r in df.itertuples()
        ]
    cols = [
        "trial_id",
        "subject",
        "environment",
        "route",
        "seat",
        "alternate_route",
        "recorded_at",
        "sha256",
        "path",
    ]
    return df[[c for c in cols if c in df]].sort_values(
        ["subject", "environment", "route", "recorded_at"], ignore_index=True
    )


def _resolve_environment_by_order(df: pd.DataFrame) -> pd.DataFrame:
    """Assign env 1/2 to recordings without env in the folder name (subject 006)."""
    df = df.copy()
    unknown = df["environment"] == 0
    for (subject, route), group in df[unknown].groupby(["subject", "route"]):
        if len(group) != 10:
            raise ValueError(f"{subject} route {route}: expected 10 recordings, got {len(group)}")
        order = group.sort_values("recorded_at").index
        df.loc[order[:5], "environment"] = 1
        df.loc[order[5:], "environment"] = 2
    return df


def load_recording(path: str | Path) -> dict[str, pd.DataFrame]:
    """Load sensor CSVs from one phyphox zip.

    Returns ``{key: DataFrame}`` with column ``t`` (s) and ``x, y, z`` (device frame;
    orientation additionally keeps quaternion ``w``). Missing sensors are omitted.
    Also returns ``"events"`` from ``meta/time.csv`` (START/PAUSE).
    """
    out: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        for fname, key in SENSOR_FILES.items():
            if fname not in names:
                continue
            with z.open(fname) as fh:
                raw = pd.read_csv(fh)
            if key == "orientation":
                raw = raw.rename(columns={"Time (s)": "t"})[["t", "w", "x", "y", "z"]]
            else:
                raw = raw.iloc[:, :4]
                raw.columns = ["t", "x", "y", "z"]
            out[key] = raw
        if "meta/time.csv" in names:
            with z.open("meta/time.csv") as fh:
                out["events"] = pd.read_csv(fh)
    return out
