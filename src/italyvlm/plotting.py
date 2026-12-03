"""Figures for the Italy ground-motion project."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

INK, MUTED = "#1f2328", "#6e7781"
CMAP = "RdBu"            # red = subsidence, blue = uplift
FLAG_STYLE = {"short": ("x", "#8c959f"), "uncertain": ("+", "#8c959f"), "inactive": ("1", "#afb8c1"),
              "transient": ("^", "#bf8700"), "local_outlier": ("D", "#8250df")}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 170, "font.size": 9.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10, "legend.frameon": False,
})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _basemap(ax, italy, neighbours, crs):
    neighbours.to_crs(crs).plot(ax=ax, color="#f6f8fa", edgecolor="#d0d7de", lw=0.5)
    italy.to_crs(crs).plot(ax=ax, color="#ffffff", edgecolor="#8c959f", lw=0.6)
    b = italy.to_crs(crs).total_bounds
    ax.set_xlim(b[0] - 60e3, b[2] + 60e3)
    ax.set_ylim(b[1] - 40e3, b[3] + 40e3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_visible(False)


def station_map(st, italy, neighbours, path, crs):
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    _basemap(ax, italy, neighbours, crs)
    g = st.to_crs(crs)
    for flag, (mk, col) in FLAG_STYLE.items():
        sub = g[g["status"] == flag]
        if len(sub):
            ax.scatter(sub.geometry.x, sub.geometry.y, marker=mk, s=18, c=col, lw=0.9,
                       label=f"excluded: {flag.replace('_', ' ')} ({len(sub)})", zorder=3)
    u = g[g["use"]]
    sc = ax.scatter(u.geometry.x, u.geometry.y, c=u["vu"], cmap=CMAP, norm=TwoSlopeNorm(0, -5, 5), s=26,
                    edgecolor=INK, lw=0.4, zorder=4, label=f"used ({len(u)})")
    fig.colorbar(sc, ax=ax, shrink=0.55, label="Vertical velocity (mm/yr)", extend="both")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("GNSS vertical velocities (NGL MIDAS) and quality flags", loc="left")
    _save(fig, path)


def surface_maps(mean, std, transform, used, italy, neighbours, path, crs):
    from rasterio.plot import plotting_extent
    ext = plotting_extent(mean, transform)
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.6))
    for ax, arr, title, cmap, norm, lab in (
        (axes[0], mean, "Vertical land motion (Gaussian process mean)", CMAP, TwoSlopeNorm(0, -4, 4), "mm/yr"),
        (axes[1], std, "Prediction uncertainty (1σ)", "Greys", None, "mm/yr"),
    ):
        _basemap(ax, italy, neighbours, crs)
        im = ax.imshow(arr, extent=ext, cmap=cmap, norm=norm, vmin=None if norm else 0,
                       vmax=None if norm else float(np.nanpercentile(arr, 98)), zorder=2, interpolation="nearest")
        g = used.to_crs(crs)
        ax.scatter(g.geometry.x, g.geometry.y, s=4, c=INK, zorder=3)
        fig.colorbar(im, ax=ax, shrink=0.55, label=lab, extend="both" if norm else "max")
        ax.set_title(title, loc="left")
        ax.set_xlabel("")
        ax.set_ylabel("")
    _save(fig, path)


def cv_figure(cv, v, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axes[0]
    names = [r.method for r in cv]
    ax.barh(names, [r.rmse for r in cv], color=["#0969da", "#8c959f", "#d0d7de"])
    for i, r in enumerate(cv):
        ax.text(r.rmse, i, f"  {r.rmse:.2f}", va="center", fontsize=9)
    ax.set_xlabel("RMSE on held-out spatial blocks (mm/yr)")
    ax.invert_yaxis()
    ax.set_title("Spatially blocked cross-validation", loc="left")
    ax = axes[1]
    gp = cv[0].predictions
    ax.scatter(v, gp, s=12, c="#0969da", alpha=0.7)
    lim = [min(v.min(), gp.min()) - 0.5, max(v.max(), gp.max()) + 0.5]
    ax.plot(lim, lim, color=MUTED, lw=0.8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Observed GNSS vertical velocity (mm/yr)")
    ax.set_ylabel("GP prediction from other blocks (mm/yr)")
    ax.set_title("Held-out predictions (Gaussian process)", loc="left")
    ax.grid(alpha=0.25, lw=0.5)
    _save(fig, path)


def cities_figure(cities, path, horizon):
    c = cities.sort_values("vlm_mm_yr")
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(c) + 1.2))
    col = np.where(c["vlm_mm_yr"] < 0, "#cf222e", "#0969da")
    ax.barh(c["city"], c["vlm_mm_yr"], xerr=2 * c["vlm_std_mm_yr"], color=col, alpha=0.85,
            error_kw={"lw": 0.8, "ecolor": MUTED})
    ax.axvline(0, color=INK, lw=0.7)
    ax.invert_yaxis()
    ax.set_xlabel("Vertical land motion (mm/yr, ±2σ)")
    ax.set_title(f"Coastal cities: land motion (negative = sinking adds to sea-level rise; ×{horizon} yr = mm by 2050)",
                 loc="left", fontsize=9.5)
    ax.grid(alpha=0.25, lw=0.5, axis="x")
    _save(fig, path)


def egms_figure(grid, hs, cmp, cfg, path):
    n = 2 if len(cmp) else 1
    fig, axes = plt.subplots(1, n, figsize=(6.5 * n, 6))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    sc = ax.scatter(grid["x"] / 1e3, grid["y"] / 1e3, c=grid["v_median"], s=1, cmap=CMAP,
                    norm=TwoSlopeNorm(0, -10, 10), marker="s", rasterized=True)
    if len(hs):
        top = hs.head(10)
        ax.scatter(top.geometry.x / 1e3, top.geometry.y / 1e3, s=60, facecolor="none", edgecolor=INK)
    fig.colorbar(sc, ax=ax, shrink=0.7, label=f"EGMS vertical velocity, median per {cfg['grid_m']} m cell (mm/yr)")
    ax.set_aspect("equal")
    ax.set_xlabel("Easting (km, EPSG:3035)")
    ax.set_ylabel("Northing (km)")
    ax.set_title(f"EGMS {cfg['product']} {cfg['component']} {cfg['period']}: hotspots ≤ {cfg['hotspot_mm_yr']} mm/yr",
                 loc="left")
    if len(cmp):
        ax = axes[1]
        ax.errorbar(cmp["gnss_vu"], cmp["egms_vu"], xerr=2 * cmp["gnss_su"], fmt="o", ms=4, color="#0969da")
        lim = [min(cmp["gnss_vu"].min(), cmp["egms_vu"].min()) - 1, max(cmp["gnss_vu"].max(), cmp["egms_vu"].max()) + 1]
        ax.plot(lim, lim, color=MUTED, lw=0.8)
        ax.set_xlabel("GNSS (MIDAS) vertical velocity (mm/yr)")
        ax.set_ylabel(f"EGMS median within {cfg['gnss_match_radius_m']} m (mm/yr)")
        ax.set_title(f"GNSS vs EGMS at {len(cmp)} co-located stations", loc="left")
        ax.grid(alpha=0.25, lw=0.5)
    _save(fig, path)
