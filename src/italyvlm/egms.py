"""European Ground Motion Service (EGMS) ingestion and screening.

EGMS Level-3 "Ortho" products are Sentinel-1 persistent-scatterer results
calibrated to a GNSS model, decomposed into vertical (U) and east-west (E)
motion and resampled to a 100 m grid in ETRS89-LAEA (EPSG:3035). They are
distributed as 100 km x 100 km tiles (zip -> CSV), one row per point with
velocity statistics followed by one column per acquisition date (YYYYMMDD).

Pipeline: zip -> DuckDB ``read_csv`` (only the needed columns) -> GeoParquet
per tile -> SQL aggregation on a regular grid -> hotspots and a GNSS check.
DuckDB is used without its spatial extension: the data are already in a
projected CRS, so gridding is integer arithmetic on easting/northing.
"""
from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd

from .io import download

CRS = "EPSG:3035"
REQUIRED = ("easting", "northing", "mean_velocity")
OPTIONAL = ("pid", "height", "rmse", "mean_velocity_std", "acceleration", "acceleration_std",
            "seasonality", "seasonality_std")
DATE_COL = re.compile(r"^\d{8}$")


def tile_filename(tile: str, product: str, component: str, period: str, version: int) -> str:
    return f"EGMS_{product}_{tile}_100km_{component}_{period}_{version}.zip"


def tile_bounds(tile: str) -> tuple[float, float, float, float]:
    """``E45N24`` -> (4.5e6, 2.4e6, 4.6e6, 2.5e6) in EPSG:3035 metres."""
    m = re.fullmatch(r"E(\d+)N(\d+)", tile)
    if not m:
        raise ValueError(f"bad tile id {tile!r}")
    e, n = int(m.group(1)) * 1e5, int(m.group(2)) * 1e5
    return e, n, e + 1e5, n + 1e5


def fetch_tiles(cfg: dict, raw_dir: Path) -> list[Path]:
    """Return local zip paths for the configured AOIs, downloading if EGMS_TOKEN is set."""
    token = os.environ.get("EGMS_TOKEN", "").strip()
    out = []
    egms_dir = Path(raw_dir) / "egms"
    for aoi in cfg["aois"]:
        for tile in aoi["tiles"]:
            name = tile_filename(tile, cfg["product"], cfg["component"], cfg["period"], cfg["version"])
            dest = egms_dir / name
            if not dest.exists() and token:
                print(f"  downloading {name}")
                download(cfg["url"].format(name=name, token=token), dest)
            if dest.exists():
                out.append(dest)
    return out


def ingest_zip(zip_path: Path, out_dir: Path) -> Path:
    """Extract the CSV from an EGMS zip and write the point table as GeoParquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / (Path(zip_path).stem + ".parquet")
    if target.exists():
        return target
    with zipfile.ZipFile(zip_path) as z:
        csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        z.extract(csv_name, out_dir)
    csv_path = out_dir / csv_name
    try:
        return ingest_csv(csv_path, target)
    finally:
        csv_path.unlink(missing_ok=True)


def ingest_csv(csv_path: Path, target: Path) -> Path:
    con = duckdb.connect()
    header = con.execute(f"SELECT * FROM read_csv_auto('{csv_path}') LIMIT 0").df().columns
    cols = [c for c in header if c in REQUIRED + OPTIONAL]
    missing = [c for c in REQUIRED if c not in cols]
    if missing:
        raise ValueError(f"{csv_path.name}: missing columns {missing}")
    dates = [c for c in header if DATE_COL.match(c)]
    df = con.execute(f"SELECT {', '.join(cols)} FROM read_csv_auto('{csv_path}')").df()
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["easting"], df["northing"]), crs=CRS)
    gdf.attrs["n_dates"] = len(dates)
    gdf["tile"] = re.sub(r"\.csv$", "", Path(csv_path).name)
    gdf.to_parquet(target, index=False)          # GeoParquet (geometry metadata written by geopandas)
    return target


def grid_stats(parquet_glob: str, cell_m: float, min_points: int) -> pd.DataFrame:
    """Median / 10th percentile velocity per grid cell, computed in DuckDB."""
    con = duckdb.connect()
    q = f"""
        SELECT
            CAST(floor(easting / {cell_m}) AS BIGINT) AS ix,
            CAST(floor(northing / {cell_m}) AS BIGINT) AS iy,
            count(*)                                  AS n,
            median(mean_velocity)                     AS v_median,
            quantile_cont(mean_velocity, 0.10)        AS v_p10,
            min(mean_velocity)                        AS v_min
        FROM read_parquet('{parquet_glob}')
        GROUP BY ix, iy
        HAVING count(*) >= {min_points}
    """
    g = con.execute(q).df()
    g["x"] = (g["ix"] + 0.5) * cell_m
    g["y"] = (g["iy"] + 0.5) * cell_m
    return g


def hotspots(grid: pd.DataFrame, threshold: float, cell_m: float) -> gpd.GeoDataFrame:
    """Contiguous clusters of cells whose median velocity is below ``threshold`` (mm/yr)."""
    from scipy import ndimage

    sub = grid[grid["v_median"] <= threshold]
    if sub.empty:
        return gpd.GeoDataFrame(columns=["cluster", "n_cells", "area_km2", "v_min", "v_median", "geometry"],
                                geometry="geometry", crs=CRS)
    ix0, iy0 = sub["ix"].min(), sub["iy"].min()
    img = np.zeros((sub["iy"].max() - iy0 + 1, sub["ix"].max() - ix0 + 1), int)
    img[sub["iy"] - iy0, sub["ix"] - ix0] = 1
    lab, _ = ndimage.label(img, structure=np.ones((3, 3)))
    sub = sub.assign(cluster=lab[sub["iy"] - iy0, sub["ix"] - ix0])
    rows = []
    for c, g in sub.groupby("cluster"):
        rows.append({"cluster": int(c), "n_cells": len(g), "area_km2": len(g) * (cell_m / 1e3) ** 2,
                     "v_min": g["v_median"].min(), "v_median": g["v_median"].median(),
                     "x": np.average(g["x"], weights=-g["v_median"]), "y": np.average(g["y"], weights=-g["v_median"])})
    out = pd.DataFrame(rows).sort_values("area_km2", ascending=False)
    return gpd.GeoDataFrame(out, geometry=gpd.points_from_xy(out["x"], out["y"]), crs=CRS)


def compare_with_gnss(parquet_glob: str, gnss: gpd.GeoDataFrame, radius_m: float) -> pd.DataFrame:
    """Median EGMS vertical velocity within ``radius_m`` of each GNSS station."""
    g = gnss.to_crs(CRS)
    con = duckdb.connect()
    rows = []
    for _, st in g.iterrows():
        x, y = st.geometry.x, st.geometry.y
        r = con.execute(f"""
            SELECT count(*) AS n, median(mean_velocity) AS v
            FROM read_parquet('{parquet_glob}')
            WHERE easting BETWEEN {x - radius_m} AND {x + radius_m}
              AND northing BETWEEN {y - radius_m} AND {y + radius_m}
              AND (easting - {x})^2 + (northing - {y})^2 <= {radius_m ** 2}
        """).fetchone()
        if r[0]:
            rows.append({"station": st["station"], "gnss_vu": st["vu"], "gnss_su": st["su"],
                         "egms_vu": r[1], "egms_n": r[0], "diff": r[1] - st["vu"]})
    return pd.DataFrame(rows)
