"""Italy vertical land motion: GNSS velocity field + optional EGMS InSAR screening.

    python -m italyvlm                # full run (downloads ~70 MB of open data on first run)
    python -m italyvlm --offline      # reuse cached downloads
    EGMS_TOKEN=... python -m italyvlm # also fetch EGMS tiles for the configured areas
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.transform import from_origin

from . import egms, interpolate, io, plotting, qa


def run(config_path: Path, offline: bool = False) -> dict:
    root = config_path.parent
    with open(config_path, "rb") as f:
        cfg = tomllib.load(f)
    raw = root / cfg["data"]["raw_dir"]
    out = root / "results"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    crs = cfg["interpolation"]["crs"]

    # 1. data -------------------------------------------------------------------
    midas_path = raw / "midas.EU.txt"
    ne = {name: raw / f"{name}.geojson" for name in cfg["data"]["natural_earth_layers"]}
    if not offline:
        print("Downloading open data (cached after the first run)...")
        io.download(cfg["data"]["midas_url"], midas_path)
        for name, p in ne.items():
            io.download(f"{cfg['data']['natural_earth_base']}/{name}.geojson", p)
    italy = io.italy_outline(ne["ne_50m_admin_0_countries"])
    world = gpd.read_file(ne["ne_50m_admin_0_countries"])
    neighbours = world[world.intersects(italy.to_crs(3035).buffer(300e3).to_crs(4326).union_all())]

    # 2. stations + QA ----------------------------------------------------------
    midas = io.read_midas(midas_path)
    mask = italy.to_crs(3035).buffer(cfg["qa"]["country_buffer_km"] * 1e3).to_crs(4326).union_all()
    st = midas[midas.within(mask)].reset_index(drop=True)
    st = qa.basic_flags(st, cfg["qa"])
    xy = io.to_km(st, crs)
    st = qa.flag_local_outliers(st, xy, cfg["qa"])
    st["x_km"], st["y_km"] = xy[:, 0], xy[:, 1]
    st.to_parquet(out / "gnss_stations.parquet", index=False)
    st.drop(columns="geometry").to_csv(out / "gnss_stations.csv", index=False, float_format="%.4f")
    counts = st["status"].value_counts().to_dict()
    print(f"{len(st)} GNSS stations in Italy: " + ", ".join(f"{k} {v}" for k, v in counts.items()))

    used = st[st["use"]].reset_index(drop=True)
    xy_u = used[["x_km", "y_km"]].to_numpy()
    v, s = used["vu"].to_numpy(), used["su"].to_numpy()
    icfg = cfg["interpolation"]
    gp_kw = {"length_scale_km": icfg["gp_length_scale_km"], "nu": icfg["gp_nu"]}
    idw_kw = {"power": icfg["idw_power"], "k": icfg["idw_neighbours"]}

    # 3. spatially blocked cross-validation --------------------------------------
    print("Cross-validating (spatial blocks)...")
    cv = interpolate.block_cv(xy_u, v, s, icfg["cv_block_km"], icfg["cv_folds"], gp_kw, idw_kw)
    cv_df = pd.DataFrame([{"method": r.method, "rmse_mm_yr": r.rmse, "mae_mm_yr": r.mae, "bias_mm_yr": r.bias,
                           "coverage_2sigma": r.coverage_2sigma} for r in cv])
    cv_df.to_csv(out / "cv_metrics.csv", index=False, float_format="%.3f")
    for r in cv:
        print(f"  {r.method:17s} RMSE {r.rmse:.2f}  MAE {r.mae:.2f} mm/yr")

    # 4. final GP surface -> Cloud-Optimised GeoTIFFs ----------------------------
    gp = interpolate.make_gp(sigma=s, **gp_kw).fit(xy_u, v)
    italy_3035 = italy.to_crs(crs)
    xs, ys = interpolate.regular_grid(np.array(italy_3035.total_bounds) / 1e3, icfg["grid_km"])
    X, Y = np.meshgrid(xs, ys[::-1])
    inside = shapely.contains_xy(italy_3035.union_all(), X * 1e3, Y * 1e3)
    mean = np.full(X.shape, np.nan, "float32")
    std = np.full(X.shape, np.nan, "float32")
    m_, s_ = gp.predict(np.column_stack([X[inside], Y[inside]]), return_std=True)
    mean[inside], std[inside] = m_, s_
    step = icfg["grid_km"] * 1e3
    transform = from_origin((xs[0] - icfg["grid_km"] / 2) * 1e3, (ys[-1] + icfg["grid_km"] / 2) * 1e3, step, step)
    for name, arr in (("vlm_mean_mm_yr", mean), ("vlm_std_mm_yr", std)):
        write_cog(out / f"{name}.tif", arr, transform, crs)
    print(f"  GP kernel: {gp.kernel_}")

    # 5. coastal cities ----------------------------------------------------------
    ccfg = cfg["cities"]
    places = io.clip_layer(ne["ne_10m_populated_places_simple"], italy, buffer_km=15)
    places = places[places["adm0name"] == "Italy"]
    coast = io.clip_layer(ne["ne_10m_coastline"], italy, buffer_km=10).to_crs(crs)
    places = places[places["pop_max"] >= ccfg["min_population"]].to_crs(crs)
    dist = places.geometry.apply(lambda p: coast.distance(p).min() / 1e3)
    cities = places[dist <= ccfg["coast_distance_km"]].copy()
    cxy = np.column_stack([cities.geometry.x, cities.geometry.y]) / 1e3
    cm, cs = gp.predict(cxy, return_std=True)
    nn_d, nn_i = interpolate.cKDTree(xy_u).query(cxy)
    cities = pd.DataFrame({
        "city": cities["name"].to_numpy(), "population": cities["pop_max"].astype(int).to_numpy(),
        "vlm_mm_yr": cm, "vlm_std_mm_yr": cs,
        "rsl_contribution_mm": -cm * ccfg["horizon_years"], "rsl_contribution_2sigma_mm": 2 * cs * ccfg["horizon_years"],
        "nearest_gnss": used["station"].to_numpy()[nn_i], "nearest_gnss_km": nn_d,
    }).sort_values("vlm_mm_yr").reset_index(drop=True)
    cities.to_csv(out / "coastal_cities.csv", index=False, float_format="%.2f")

    # 6. railway exposure (screening level, Natural Earth 1:10M) -----------------
    rail = io.clip_layer(ne["ne_10m_railroads"], italy).to_crs(crs)
    rail = rail.clip(italy_3035)
    seg = rail.geometry.segmentize(1000).explode(index_parts=False)
    pts = []
    for line in seg:
        c = np.asarray(line.coords)
        for a, b in zip(c[:-1], c[1:]):
            pts.append(((a + b) / 2, np.hypot(*(b - a))))
    mid = np.array([p[0] for p in pts]) / 1e3
    length_km = np.array([p[1] for p in pts]) / 1e3
    rm, rs = gp.predict(mid, return_std=True)
    sinking = (rm <= -1.0) & (rm + 2 * rs < 0)
    rail_summary = {"railway_km_total": float(length_km.sum()),
                    "railway_km_subsiding_gt1mm": float(length_km[sinking].sum()),
                    "railway_km_subsiding_gt2mm": float(length_km[sinking & (rm <= -2.0)].sum())}

    # 7. EGMS (optional) ---------------------------------------------------------
    egms_summary = run_egms(cfg["egms"], raw, out, figs, used)

    # 8. figures + summary -------------------------------------------------------
    print("Drawing figures...")
    plotting.station_map(st, italy, neighbours, figs / "fig1_gnss_stations.png", crs)
    plotting.surface_maps(mean, std, transform, used, italy, neighbours, figs / "fig2_vlm_surface.png", crs)
    plotting.cv_figure(cv, v, figs / "fig3_cross_validation.png")
    plotting.cities_figure(cities, figs / "fig4_coastal_cities.png", ccfg["horizon_years"])
    summary = {
        "stations_total": int(len(st)), "stations_used": int(st["use"].sum()), "status_counts": counts,
        "gp_kernel": str(gp.kernel_), "cv": cv_df.to_dict(orient="records"), "railways": rail_summary,
        "egms": egms_summary,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    write_summary_md(out, st, cv_df, cities, rail_summary, egms_summary, gp)
    print(f"Done. Results in {out}")
    return summary


def run_egms(cfg: dict, raw: Path, out: Path, figs: Path, gnss: gpd.GeoDataFrame) -> dict:
    zips = egms.fetch_tiles(cfg, raw)
    if not zips:
        print("EGMS: no tiles found (set EGMS_TOKEN or place zips in data/raw/egms/); skipping layer 2.")
        return {"status": "skipped"}
    pq_dir = out / "egms" / "parquet"
    for z in zips:
        print(f"EGMS: ingesting {z.name}")
        egms.ingest_zip(z, pq_dir)
    glob = str(pq_dir / "*.parquet")
    grid = egms.grid_stats(glob, cfg["grid_m"], cfg["min_points"])
    grid.to_parquet(out / "egms" / "grid_stats.parquet", index=False)
    hs = egms.hotspots(grid, cfg["hotspot_mm_yr"], cfg["grid_m"])
    hs.to_file(out / "egms" / "hotspots.geojson", driver="GeoJSON")
    cmp = egms.compare_with_gnss(glob, gnss, cfg["gnss_match_radius_m"])
    cmp.to_csv(out / "egms" / "gnss_vs_egms.csv", index=False, float_format="%.3f")
    plotting.egms_figure(grid, hs, cmp, cfg, figs / "fig5_egms_hotspots.png")
    res = {"status": "ok", "tiles": [z.name for z in zips], "cells": int(len(grid)),
           "hotspot_clusters": int(len(hs)), "hotspot_area_km2": float(hs["area_km2"].sum()) if len(hs) else 0.0}
    if len(cmp):
        res |= {"gnss_matches": int(len(cmp)), "gnss_diff_median": float(cmp["diff"].median()),
                "gnss_diff_rmse": float(np.sqrt(np.mean(cmp["diff"] ** 2)))}
    return res


def write_cog(path: Path, arr: np.ndarray, transform, crs: str):
    profile = {"driver": "COG", "dtype": "float32", "count": 1, "height": arr.shape[0], "width": arr.shape[1],
               "crs": crs, "transform": transform, "nodata": np.nan, "compress": "DEFLATE"}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr, 1)


def write_summary_md(out, st, cv_df, cities, rail, egms_res, gp):
    L = ["# Results summary (auto-generated by `python -m italyvlm`)", ""]
    L += ["## GNSS stations", "", "| Status | Stations |", "|---|---:|"]
    L += [f"| {k} | {v} |" for k, v in st["status"].value_counts().items()]
    L += ["", "Most negative vertical velocities among *used* stations:", "",
          "| Station | Lat | Lon | Span (yr) | Up (mm/yr) |", "|---|---:|---:|---:|---:|"]
    for _, r in st[st["use"]].nsmallest(8, "vu").iterrows():
        L.append(f"| {r.station} | {r.lat:.3f} | {r.lon:.3f} | {r.duration_yr:.1f} | {r.vu:.2f} ± {r.su:.2f} |")
    L += ["", "Stations in transient-deformation zones (excluded from the regional surface):", "",
          "| Station | Zone | Up (mm/yr) |", "|---|---|---:|"]
    for _, r in st[(st["status"] == "transient")].sort_values("vu").iterrows():
        L.append(f"| {r.station} | {r.transient_zone} | {r.vu:.1f} ± {r.su:.1f} |")
    L += ["", "## Interpolation: spatially blocked cross-validation", "",
          "| Method | RMSE (mm/yr) | MAE (mm/yr) | Bias (mm/yr) | 2σ coverage |", "|---|---:|---:|---:|---:|"]
    for _, r in cv_df.iterrows():
        cov = "–" if pd.isna(r.coverage_2sigma) else f"{100 * r.coverage_2sigma:.0f}%"
        L.append(f"| {r.method} | {r.rmse_mm_yr:.2f} | {r.mae_mm_yr:.2f} | {r.bias_mm_yr:+.2f} | {cov} |")
    L += ["", f"Fitted kernel: `{gp.kernel_}`", "", "## Coastal cities (land-motion contribution to relative sea level)", "",
          "| City | Population | VLM (mm/yr) | Extra relative sea-level rise by 2050 (mm) | Nearest GNSS (km) |",
          "|---|---:|---:|---:|---|"]
    for _, r in cities.iterrows():
        L.append(f"| {r.city} | {r.population:,} | {r.vlm_mm_yr:+.2f} ± {r.vlm_std_mm_yr:.2f} | "
                 f"{r.rsl_contribution_mm:+.0f} ± {r.rsl_contribution_2sigma_mm:.0f} | {r.nearest_gnss} ({r.nearest_gnss_km:.0f}) |")
    L += ["", "## Railways (Natural Earth 1:10M, screening only)", "",
          f"* Mapped railway in Italy: {rail['railway_km_total']:.0f} km",
          f"* Over ground subsiding faster than 1 mm/yr (significant at 2σ): {rail['railway_km_subsiding_gt1mm']:.0f} km",
          f"* ... faster than 2 mm/yr: {rail['railway_km_subsiding_gt2mm']:.0f} km",
          "", "## EGMS layer", "", f"```\n{json.dumps(egms_res, indent=2, default=float)}\n```"]
    (out / "summary.md").write_text("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("config.toml"))
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args(argv)
    if not a.config.exists():
        sys.exit(f"Config not found: {a.config} (run from the project root)")
    run(a.config.resolve(), offline=a.offline)


if __name__ == "__main__":
    main()
