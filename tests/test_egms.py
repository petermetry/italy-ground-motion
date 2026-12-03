import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from italyvlm import egms


def test_tile_naming_and_bounds():
    assert egms.tile_filename("E45N24", "L3", "U", "2020_2024", 1) == "EGMS_L3_E45N24_100km_U_2020_2024_1.zip"
    assert egms.tile_bounds("E45N24") == (4.5e6, 2.4e6, 4.6e6, 2.5e6)
    with pytest.raises(ValueError):
        egms.tile_bounds("X1Y2")


def test_ingest_grid_hotspot(egms_csv, tmp_path):
    pq = egms.ingest_csv(egms_csv, tmp_path / "t.parquet")
    g = gpd.read_parquet(pq)
    assert g.crs.to_epsg() == 3035 and len(g) == 10_000
    assert "20200105" not in g.columns            # time series columns are not carried
    assert egms.grid_stats(str(pq), cell_m=500, min_points=1)["n"].sum() == 10_000
    grid = egms.grid_stats(str(pq), cell_m=500, min_points=5)
    assert grid["n"].min() >= 5
    hs = egms.hotspots(grid, threshold=-5.0, cell_m=500)
    assert len(hs) == 1                           # one connected bowl
    c = hs.iloc[0]
    assert abs(c.x - 4_510_000) < 600 and abs(c.y - 2_410_000) < 600
    assert c.v_min < -12


def test_compare_with_gnss(egms_csv, tmp_path):
    pq = egms.ingest_csv(egms_csv, tmp_path / "t.parquet")
    st = gpd.GeoDataFrame({"station": ["CNTR", "EDGE", "AWAY"], "vu": [-14.0, 0.0, 0.0], "su": [0.5, 0.5, 0.5]},
                          geometry=gpd.points_from_xy([4_510_000, 4_501_000, 4_800_000],
                                                      [2_410_000, 2_401_000, 2_800_000]), crs=3035)
    cmp = egms.compare_with_gnss(str(pq), st.to_crs(4326), radius_m=300)
    assert list(cmp["station"]) == ["CNTR", "EDGE"]
    assert abs(cmp.set_index("station").loc["CNTR", "diff"]) < 1.5


def test_full_layer_from_zip(egms_csv, tmp_path, monkeypatch):
    from italyvlm.pipeline import run_egms
    raw = tmp_path / "raw"
    (raw / "egms").mkdir(parents=True)
    with zipfile.ZipFile(raw / "egms" / "EGMS_L3_E45N24_100km_U_2020_2024_1.zip", "w") as z:
        z.write(egms_csv, egms_csv.name)
    monkeypatch.delenv("EGMS_TOKEN", raising=False)
    cfg = {"aois": [{"name": "test", "tiles": ["E45N24"]}], "product": "L3", "component": "U",
           "period": "2020_2024", "version": 1, "url": "unused", "grid_m": 500, "hotspot_mm_yr": -5.0,
           "min_points": 5, "gnss_match_radius_m": 300}
    gnss = gpd.GeoDataFrame({"station": ["CNTR"], "vu": [-14.0], "su": [0.5]},
                            geometry=gpd.points_from_xy([4_510_000], [2_410_000]), crs=3035).to_crs(4326)
    res = run_egms(cfg, raw, tmp_path / "out", tmp_path / "figs", gnss)
    assert res["status"] == "ok" and res["hotspot_clusters"] == 1 and res["gnss_matches"] == 1
    assert (tmp_path / "figs" / "fig5_egms_hotspots.png").exists()


def test_no_token_no_tiles(tmp_path, monkeypatch):
    monkeypatch.delenv("EGMS_TOKEN", raising=False)
    cfg = {"aois": [{"name": "x", "tiles": ["E45N24"]}], "product": "L3", "component": "U",
           "period": "2020_2024", "version": 1, "url": "http://invalid/{name}?id={token}"}
    assert egms.fetch_tiles(cfg, tmp_path) == []
