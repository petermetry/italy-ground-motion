"""Data access: NGL MIDAS velocities and Natural Earth layers."""
from __future__ import annotations

import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

# MIDAS velocity file columns (Blewitt et al. 2016, JGR 121; NGL documentation).
MIDAS_COLUMNS = [
    "station", "version", "t_first", "t_last", "duration_yr", "n_epochs", "n_good", "n_pairs",
    "ve", "vn", "vu", "se", "sn", "su", "e0", "n0", "u0",
    "outlier_frac_e", "outlier_frac_n", "outlier_frac_u", "sd_pairs_e", "sd_pairs_n", "sd_pairs_u",
    "n_steps", "lat", "lon", "height",
]


def download(url: str, dest: Path, overwrite: bool = False, timeout: int = 300) -> Path:
    dest = Path(dest)
    if dest.exists() and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.replace(dest)
    return dest


def read_midas(path: Path) -> gpd.GeoDataFrame:
    """Read a MIDAS velocity file; velocities converted to mm/yr, longitudes to [-180, 180)."""
    df = pd.read_csv(path, sep=r"\s+", names=MIDAS_COLUMNS, comment="#")
    for c in ("ve", "vn", "vu", "se", "sn", "su"):
        df[c] = df[c] * 1000.0
    df["lon"] = ((df["lon"] + 180.0) % 360.0) - 180.0
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")


def italy_outline(countries_geojson: Path) -> gpd.GeoDataFrame:
    world = gpd.read_file(countries_geojson)
    return world[world["ADMIN"] == "Italy"][["ADMIN", "geometry"]].reset_index(drop=True)


def clip_layer(path: Path, mask: gpd.GeoDataFrame, buffer_km: float = 0.0) -> gpd.GeoDataFrame:
    """Read a (large) Natural Earth layer and keep the features intersecting the buffered mask."""
    m = mask.to_crs(3035).buffer(buffer_km * 1e3).to_crs(4326).union_all()
    xmin, ymin, xmax, ymax = m.bounds
    layer = gpd.read_file(path, bbox=(xmin, ymin, xmax, ymax))
    return layer[layer.intersects(m)].reset_index(drop=True)


def to_km(gdf: gpd.GeoDataFrame, crs: str) -> np.ndarray:
    g = gdf.to_crs(crs)
    return np.column_stack([g.geometry.x.to_numpy(), g.geometry.y.to_numpy()]) / 1e3
