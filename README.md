# Is Italy sinking? A national vertical-land-motion screen from open GNSS and InSAR

A reproducible pipeline that turns open geodetic data into a national map of vertical land motion (VLM)
for Italy, with uncertainties, and screens it for what matters: subsiding coastal cities and
infrastructure. It has two layers:

1. **GNSS layer (runs out of the box):** 876 permanent GNSS stations from the Nevada Geodetic Laboratory
   go through quality control. A Gaussian process (kriging) then builds a 5 km national VLM surface with
   prediction uncertainty, validated by spatially blocked cross-validation.
2. **InSAR layer (EGMS, optional):** European Ground Motion Service Ortho tiles are loaded into GeoParquet
   with DuckDB. A 500 m grid screens them for subsidence hotspots, and the result is checked against
   co-located GNSS stations. It needs a free EGMS download token. Everything is tested on files with the
   real EGMS layout.

![VLM surface](results/figures/fig2_vlm_surface.png)

## Key results (GNSS layer)

* **542 of 876 stations** pass quality control. Every exclusion is flagged and mapped: 99 too short,
  99 too uncertain, 118 inactive, 15 in transient zones (volcanic, or post-seismic after 2016 Norcia),
  and 3 inconsistent with their neighbours.
* **Fastest regional subsidence:** the Bologna–Persiceto area (PER3 −7.4, SGIP −5.0, BLGN −3.8 mm/yr) and
  the Po delta (PTO1 −5.2, TGPO −5.1 mm/yr). Both are known zones of subsidence from groundwater and
  gas extraction and the compaction of young sediments.
* **Coastal cities:** Venice (−1.6 ± 0.4 mm/yr), Ravenna (−1.6 ± 0.5) and Pescara (−1.6 ± 0.4) are sinking
  fastest among coastal cities over 50,000 people. That adds about **4 cm of relative sea-level rise by
  2050** on top of the ocean's own rise. ([table](results/coastal_cities.csv))
* **Railways:** about 1,170 km of mapped main line lies on ground sinking significantly faster than
  1 mm/yr, and about 360 km faster than 2 mm/yr. This is a screening number at 1:10M scale.
* **Interpolation honesty:** on held-out 75 km blocks, the GP's RMSE is **0.92 mm/yr**, against 0.91 for
  IDW and 1.13 for a constant. Its 2σ intervals cover **96%** of held-out stations, so the uncertainty
  map is calibrated. The gap to the constant is small because most of Italy moves less than 1 mm/yr,
  and the strong signals are local. That is exactly why the dense InSAR layer exists.

![Stations and QA flags](results/figures/fig1_gnss_stations.png)

## Pipeline

```
MIDAS velocities ──► Italy clip (5 km buffer) ──► QA flags ──► GeoParquet
                                                      │
                     spatially blocked CV ◄───────────┤
                                                      ▼
                                    Gaussian process ──► 5 km VLM + σ (Cloud-Optimised GeoTIFF)
                                                      │
                     coastal cities, railways ◄───────┘

EGMS tiles (zip) ──► DuckDB read_csv ──► GeoParquet ──► SQL grid stats ──► hotspots + GNSS check
```

* **Velocities:** [MIDAS](https://doi.org/10.1002/2015JB012552), a trend estimator built on station
  position pairs one year apart. It is robust to steps, seasonality and outliers without a hand-made
  trajectory model.
* **Quality control** ([`qa.py`](src/italyvlm/qa.py)) flags stations rather than dropping them:
  * *short*: under 3 years of data
  * *uncertain*: σ_up above 1.5 mm/yr
  * *inactive*: no data since 2018
  * *transient*: volcanic areas and the 2016 Amatrice–Norcia post-seismic zone (MIDAS removes the
    coseismic step but not the decay after it)
  * *local outlier*: robust z-score above 3 against the 8 nearest neighbours
* **Interpolation** ([`interpolate.py`](src/italyvlm/interpolate.py)): a Matérn-3/2 GP plus a nugget,
  with each station's own variance on the diagonal and hyper-parameters fitted by maximum likelihood
  (fitted correlation length about 64 km). This is simple kriging with an estimated covariance. Validation
  holds out whole 75 km blocks, because random K-fold leaks information when neighbouring stations
  share signal.
* **Outputs:** GeoParquet (stations), COG GeoTIFF in EPSG:3035 (VLM mean and σ), CSV tables and figures.

## EGMS layer

```bash
# 1. free account at https://egms.land.copernicus.eu  →  copy your download token
# 2. Windows PowerShell:  $env:EGMS_TOKEN = "..."     |  bash:  export EGMS_TOKEN=...
python -m italyvlm --offline        # downloads the three configured tiles (Venice/Po delta, Bologna/Ravenna, Naples)
```

The tiles and screening parameters are in [`config.toml`](config.toml). The layer writes
`results/egms/` (GeoParquet points, a grid-statistics parquet, hotspots GeoJSON, GNSS-vs-EGMS table) and
`fig5_egms_hotspots.png`. DuckDB runs without its spatial extension, because EGMS is already in projected
metres and gridding is integer arithmetic. The same code therefore runs anywhere `pip install duckdb`
does.

## Figures

| | |
|---|---|
| ![CV](results/figures/fig3_cross_validation.png) | ![Cities](results/figures/fig4_coastal_cities.png) |

## Limitations

* MIDAS gives one linear velocity per station over its whole span. Non-linear motion is averaged.
* Many Italian GNSS stations sit on buildings. Building settlement looks like ground subsidence, and the
  neighbour test catches only the clear cases.
* The GNSS surface is regional (correlation length ~64 km). Subsidence bowls of a few km, such as Venice
  lagoon islands or individual gas fields, need InSAR.
* Railways come from Natural Earth 1:10M, so they're for national screening only. Swap in OpenStreetMap
  for engineering use.

## Reproduce

```bash
conda env create -f environment.yml && conda activate italyvlm     # or: pip install -e ".[test]"
python -m italyvlm          # ~70 MB of open data on first run, ~20 s
pytest                      # 10 tests: parsers, QA, blocked CV, GP calibration, EGMS ingest → hotspot → GNSS check
```

## References

Blewitt et al. (2016) *JGR Solid Earth* 121 (MIDAS) · Rasmussen & Williams (2006) *Gaussian Processes for ML* ·
Roberts et al. (2017) *Ecography* 40 (spatial CV) · Crosetto et al. (2026) *Remote Sens. Environ.* (EGMS) · Natural Earth.
