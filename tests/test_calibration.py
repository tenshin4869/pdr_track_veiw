import numpy as np
import pandas as pd

from seatcount.calibration import straight_error, turn_error
from seatcount.pdr import PDRResult


def _result(headings_deg, step=0.5):
    h = np.radians(np.asarray(headings_deg, dtype=float))
    x = np.concatenate([[0.0], np.cumsum(step * np.cos(h))])
    y = np.concatenate([[0.0], np.cumsum(step * np.sin(h))])
    steps = pd.DataFrame(
        dict(heading_rad=np.concatenate([[0.0], h]), length_m=step, x=x, y=y, t=0.0)
    )
    return PDRResult(
        steps=steps,
        endpoint=(float(x[-1]), float(y[-1])),
        end_step_index=len(h) - 1,
        walk_start_s=0.0,
        walk_end_s=0.0,
        stop_start_s=0.0,
        gyro_bias=0.0,
        pre_walk_rotation_rad=0.0,
        signals=pd.DataFrame(),
    )


def test_straight_error_along_and_across():
    e = straight_error(_result([0, 0, 0, 0]), 2.0)  # ends at (2, 0)
    assert np.isclose(e["along"], 0) and np.isclose(e["across"], 0)
    e = straight_error(_result([0] * 5), 2.0)  # 2.5 m: 0.5 m too long
    assert np.isclose(e["along"], 0.5) and np.isclose(e["ratio"], 1.25)


def test_turn_error_frame_and_angle():
    # 3 m (6 steps) then a left turn of 95 deg and 2 m (4 steps)
    e = turn_error(_result([0] * 6 + [95] * 4), 2.0)
    assert e["side"] == "left" and np.isclose(e["turn_err_deg"], 5.0)
    # leg 2 tilted 5 deg further left -> end shifted to -x = left of the +y leg
    assert e["across"] > 0
    e = turn_error(_result([0] * 6 + [-90] * 8), 4.0)  # exact right turn, 4 m
    assert e["side"] == "right" and np.isclose(e["turn_err_deg"], 0.0)
    assert np.isclose(e["along"], 0) and np.isclose(e["across"], 0)


def test_pdr_sigma_and_stop_sigma():
    from seatcount.calibration import PDRErrorModel, pdr_sigma, stop_sigma

    m = PDRErrorModel(sigma0_m=0.0, per_m=0.1, turn_sd_rad=0.2)
    assert np.isclose(pdr_sigma(3.0, 0.0, m), 0.3)  # straight only
    assert np.isclose(pdr_sigma(3.0, 2.0, m), np.sqrt(0.09 + 0.16 / 2))
    assert np.isclose(stop_sigma(np.sqrt(12.0)), 1.0)  # uniform over the pitch
