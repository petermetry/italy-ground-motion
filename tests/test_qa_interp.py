from pathlib import Path

import numpy as np

from italyvlm import interpolate, io, qa

DATA = Path(__file__).parent / "data"


def test_read_midas_units_and_longitude():
    g = io.read_midas(DATA / "midas_sample.txt")
    per3 = g.set_index("station").loc["PER3"]
    assert -8 < per3.vu < -7 and 0.5 < per3.su < 1.0       # mm/yr
    assert 11.0 < per3.lon < 11.3                           # wrapped from -348.8
    assert g.crs.to_epsg() == 4326


def test_neighbour_z_flags_single_outlier():
    rng = np.random.default_rng(3)
    xy = rng.uniform(0, 200, (60, 2))
    v = rng.normal(0, 0.3, 60)
    v[7] = 6.0
    z = qa.neighbour_z(xy, v, np.full(60, 0.3), k=8, radius_km=100)
    assert abs(z[7]) > 3
    assert np.nanmax(np.abs(np.delete(z, 7))) < 3


def test_spatial_blocks_group_neighbours():
    xy = np.array([[1, 1], [2, 2], [80, 1], [81, 2], [1, 80]])
    g = interpolate.spatial_blocks(xy, 75)
    assert g[0] == g[1] and g[2] == g[3] and len(set(g)) == 3


def test_gp_recovers_smooth_field_and_beats_median():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 600, (150, 2))
    truth = lambda p: 2 * np.sin(p[:, 0] / 120) * np.cos(p[:, 1] / 150)  # noqa: E731
    v = truth(xy) + rng.normal(0, 0.2, len(xy))
    cv = interpolate.block_cv(xy, v, np.full(len(v), 0.2), block_km=75, folds=5,
                              gp_kw={"length_scale_km": 80, "nu": 1.5}, idw_kw={"power": 2, "k": 12})
    res = {r.method: r for r in cv}
    assert res["Gaussian process"].rmse < 0.6 * res["Global median"].rmse
    assert 0.85 < res["Gaussian process"].coverage_2sigma <= 1.0


def test_idw_exact_at_data():
    xy = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert np.allclose(interpolate.idw(xy, np.array([1.0, 3.0]), xy, k=2), [1.0, 3.0], atol=1e-6)
