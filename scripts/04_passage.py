"""Step 4: anchor sequences (draft §6.4), route8 mode.

A trajectory passes an anchor when one of its detected turns was assigned to that anchor's
cluster in Step 3 (scripts/03_anchors.py). The anchor sequence = those anchors in time order,
without the same anchor twice in a row. Terminal length = distance walked after the last
anchor (for the classification, §6.6).
Evaluation (labels only here): the "true" sequence of a route is its most frequent sequence
(decided 2026-10-07); exact match, missing and extra anchors.
The position + angle passage judgment of the draft was tried and set aside (2026-10-09); its
code is in git history (commit f488316, src/seatcount/passage.py).
Usage: uv run python scripts/04_passage.py
Needs outputs/03_anchors/route8/turns.csv (scripts/03_anchors.py).
Outputs (git-ignored): outputs/04_passage/{sequences,metrics,metrics_by_route}.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from seatcount.experiment import cache_for_mode, pdr_cache

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "20260917_実験データ"
SRC = ROOT / "outputs" / "03_anchors" / "route8"
OUT = ROOT / "outputs" / "04_passage"


def errors(seq: tuple, truth: tuple) -> dict:
    return dict(
        exact=seq == truth,
        missing=any(a not in seq for a in truth),
        extra=any(a not in truth for a in seq) or len(seq) > len(set(seq)),
    )


def dedup(events: list[tuple]) -> list[tuple]:
    """(t, anchor, s) sorted by time, without the same anchor twice in a row."""
    out = []
    for e in sorted(events):
        if not out or out[-1][1] != e[1]:
            out.append(e)
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cache = cache_for_mode(pdr_cache(DATA, ROOT / "outputs" / "cache" / "pdr.pkl"), "route8")
    turns = pd.read_csv(SRC / "turns.csv", keep_default_na=False)
    by_tid = dict(tuple(turns.groupby("trial_id")))
    inv = cache["inventory"].copy()

    seqs, terms = [], []
    for r in inv.itertuples():
        tr = cache["trials"][r.trial_id]
        xy = tr["steps"].iloc[: tr["end_step_index"] + 2][["x", "y"]].to_numpy()
        s_end = float(np.hypot(*np.diff(xy, axis=0).T).sum())  # walked to the endpoint
        t3 = by_tid.get(r.trial_id, turns.iloc[:0])
        ev = dedup([(x.t_mid, x.anchor_id, x.s) for x in t3.itertuples() if x.anchor_id])
        seqs.append(tuple(e[1] for e in ev))
        terms.append(s_end - (ev[-1][2] if ev else 0.0))
    inv["seq3"], inv["seq3_term"] = seqs, terms
    # "true" sequence = most frequent sequence of the route (evaluation only)
    truth = inv.groupby(["environment", "route"]).seq3.agg(lambda s: s.value_counts().index[0])
    inv["truth"] = [truth[(e, r)] for e, r in zip(inv.environment, inv.route, strict=True)]

    rows, by_route = [], []
    for env, g in inv.groupby("environment"):
        e = pd.DataFrame([errors(s, t) for s, t in zip(g.seq3, g.truth, strict=True)]).mean()
        rows.append(dict(environment=env, **e.round(3).to_dict()))
        for route, h in g.groupby("route"):
            e = pd.DataFrame([errors(s, t) for s, t in zip(h.seq3, h.truth, strict=True)]).mean()
            by_route.append(
                dict(environment=env, route=route, n=len(h), truth=" ".join(h.truth.iloc[0]))
                | e.to_dict()
            )
    m, br = pd.DataFrame(rows), pd.DataFrame(by_route)
    keep = ["trial_id", "environment", "subject", "route", "seat", "truth", "seq3", "seq3_term"]
    out = inv[keep].copy()
    for c in ("truth", "seq3"):
        out[c] = out[c].apply(" ".join)
    out.to_csv(OUT / "sequences.csv", index=False, encoding="utf-8-sig")
    m.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    br.to_csv(OUT / "metrics_by_route.csv", index=False, encoding="utf-8-sig")
    print(m.to_string(index=False))
    print(br.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
