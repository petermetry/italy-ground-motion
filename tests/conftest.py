import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def egms_csv(tmp_path):
    """A small file in the EGMS L3 Ortho CSV layout with a 6 km-wide subsidence bowl."""
    rng = np.random.default_rng(0)
    e0, n0 = 4_500_000.0, 2_400_000.0
    xs, ys = np.meshgrid(np.arange(0, 20_000, 200.0), np.arange(0, 20_000, 200.0))
    x, y = xs.ravel() + e0, ys.ravel() + n0
    r = np.hypot(x - (e0 + 10_000), y - (n0 + 10_000))
    v = -15.0 * np.exp(-(r / 3000.0) ** 2) + rng.normal(0, 0.8, x.size)
    df = pd.DataFrame({
        "pid": np.arange(x.size), "easting": x, "northing": y, "height": 5.0, "rmse": 1.5,
        "mean_velocity": v, "mean_velocity_std": 0.3, "acceleration": 0.0, "acceleration_std": 0.1,
        "seasonality": 1.0, "seasonality_std": 0.2,
    })
    for d in ("20200105", "20200111", "20200117"):
        df[d] = rng.normal(0, 2, x.size)
    p = tmp_path / "EGMS_L3_E45N24_100km_U_2020_2024_1.csv"
    df.to_csv(p, index=False)
    return p
