"""Quality control of GNSS vertical velocities.

Every station gets explicit flags rather than being silently dropped, so the
exclusions can be mapped and defended.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
from scipy.spatial import cKDTree

FLAGS = ("short", "uncertain", "inactive", "transient", "local_outlier")


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dlmb = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def basic_flags(gdf: gpd.GeoDataFrame, cfg: dict) -> gpd.GeoDataFrame:
    out = gdf.copy()
    out["short"] = out["duration_yr"] < cfg["min_duration_yr"]
    out["uncertain"] = out["su"] > cfg["max_sigma_up_mm"]
    out["inactive"] = out["t_last"] < cfg["min_last_epoch"]
    out["transient"] = False
    out["transient_zone"] = ""
    for z in cfg["transient_zones"]:
        d = haversine_km(out["lat"].to_numpy(), out["lon"].to_numpy(), z["lat"], z["lon"])
        hit = d <= z["radius_km"]
        out.loc[hit, "transient"] = True
        out.loc[hit, "transient_zone"] = f"{z['name']} ({z['kind']})"
    return out


def neighbour_z(xy_km: np.ndarray, v: np.ndarray, s: np.ndarray, k: int, radius_km: float) -> np.ndarray:
    """Robust z-score of each station against its k nearest neighbours.

    z = (v - median_nb) / sqrt(s^2 + (1.4826 MAD_nb)^2 + 0.5^2)

    The 0.5 mm/yr term stops tight neighbour clusters from flagging tiny
    differences. Stations with fewer than 3 neighbours inside the radius get NaN.
    """
    tree = cKDTree(xy_km)
    z = np.full(len(v), np.nan)
    for i in range(len(v)):
        d, j = tree.query(xy_km[i], k=k + 1, distance_upper_bound=radius_km)
        j = j[(np.isfinite(d)) & (j != i) & (j < len(v))]
        if len(j) < 3:
            continue
        med = np.median(v[j])
        mad = 1.4826 * np.median(np.abs(v[j] - med))
        z[i] = (v[i] - med) / np.sqrt(s[i] ** 2 + mad**2 + 0.25)
    return z


def flag_local_outliers(gdf: gpd.GeoDataFrame, xy_km: np.ndarray, cfg: dict) -> gpd.GeoDataFrame:
    """Flag stations inconsistent with their neighbours (monument instability, very local motion).

    Only stations that already pass the basic flags take part, both as
    candidates and as neighbours.
    """
    out = gdf.copy()
    ok = ~(out["short"] | out["uncertain"] | out["inactive"] | out["transient"]).to_numpy()
    z = np.full(len(out), np.nan)
    z[ok] = neighbour_z(xy_km[ok], out["vu"].to_numpy()[ok], out["su"].to_numpy()[ok],
                        cfg["neighbours"], cfg["neighbour_radius_km"])
    out["neighbour_z"] = z
    out["local_outlier"] = np.abs(np.nan_to_num(z)) > cfg["outlier_z"]
    out["use"] = ok & ~out["local_outlier"].to_numpy()
    out["status"] = np.select(
        [out[f] for f in FLAGS], list(FLAGS), default="used")
    return out
