# Explainer: the concepts behind each step

## Vertical land motion (VLM) and why it matters

Relative sea-level change at a coast = ocean rise + land subsidence. In the northern Adriatic the land
term is comparable to the ocean term. Venice's long tide-gauge record shows subsidence (natural plus
groundwater pumping in the 20th century) as a major part of its relative sea-level rise. A national VLM
map with uncertainty is the first step for any coastal-risk study.

## MIDAS

*Median Interannual Difference Adjusted for Skewness* (Blewitt et al. 2016):

1. Form pairs of positions about one year apart. Their slopes are velocity samples, and seasonal
   signals cancel.
2. Skip pairs that cross a known step.
3. Take the median, trim outliers beyond 2σ (from the MAD), re-take the median, and correct for skewness.
4. The uncertainty comes from the spread of the pairs, scaled for the effective number of
   independent pairs.

*Likely question: "Why not least squares?"* A least-squares fit needs a trajectory model (steps, seasonal
terms, outliers) for every station. MIDAS needs none, which is why NGL can run it on 20,000 stations.
The cost is that it assumes one linear rate.

## Quality control decisions

* **Transient zones:** MIDAS skips the coseismic jump, but post-seismic relaxation (after 2016 Norcia,
  Mw 6.5) is a smooth curve, and MIDAS turns it into a fake linear rate. Volcanic areas have real but
  very local signals that a regional surface shouldn't spread to their neighbours.
* **Neighbour test:** `z = (v − median_nb) / sqrt(σ² + MAD_nb² + 0.5²)`. The 0.5 mm/yr floor stops
  tight clusters from flagging tiny differences. Real regional subsidence (Bologna) isn't flagged,
  because its neighbours subside too.

## Gaussian process = kriging

* The covariance model is `C(h) = σ²·Matérn₃/₂(h/ℓ) + nugget·δ(h)`. Each station's measurement variance
  is added on the diagonal (`alpha`).
* Hyper-parameters (σ², ℓ, nugget) come from maximising the marginal likelihood, instead of fitting a
  variogram by eye.
* This is equivalent to simple kriging with a known mean (the median of the data) and that covariance.
* The prediction σ grows with distance from stations. Sardinia is the darkest area on the uncertainty map.
* A subtle catch: with `normalize_y=True`, scikit-learn rescales the targets but not `alpha`, which
  would mis-weight the station variances. The code centres the data itself instead (`CenteredGP`).

## Spatial cross-validation

With random K-fold, a held-out station almost always has a close neighbour in the training set, so the
error looks much better than it will be in an unsampled area. Holding out whole 75 km blocks
(`GroupKFold` on block IDs) mimics "predict in a gap". The **2σ coverage** checks the uncertainty: about
95% of held-out stations should fall inside ±2σ, and here it's 96%.

*Likely question: "GP and IDW have the same RMSE. Why bother with a GP?"* IDW gives no uncertainty and
no principled weighting by station quality. The GP's uncertainty is calibrated (96% coverage), and
that's what the city and railway screening relies on.

## EGMS

* Sentinel-1 persistent/distributed scatterer interferometry over Europe. Level 2 is line-of-sight per
  track. **Level 3 Ortho** combines ascending and descending tracks into vertical and east–west motion
  on a 100 m grid and is calibrated to a GNSS velocity model, so GNSS and EGMS aren't independent at long
  wavelengths. The GNSS check here tests the pipeline and finds local scatterer effects; it doesn't
  validate EGMS against an independent truth.
* **Why DuckDB:** a 100 km tile can hold over a million rows with about 300 date columns. DuckDB reads
  only the needed columns straight from the CSV, and the grid statistics are one `GROUP BY` on
  integer cell indices.
* **Why GeoParquet:** columnar, compressed and typed, with CRS metadata. It loads into GeoPandas,
  DuckDB, QGIS and BigQuery without conversion.
* **Hotspots:** cells with median velocity at or below −5 mm/yr are grouped into clusters of touching
  cells (8-connectivity, `scipy.ndimage.label`).

## Engineering

* One `config.toml` drives everything. Downloads are cached, and runs are deterministic (fixed seeds).
* Tests run on synthetic data built to the real file layouts, so the EGMS code path is exercised even
  without a token.
