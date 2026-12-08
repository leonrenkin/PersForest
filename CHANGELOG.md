# Changelog

## v0.1.1

Patch release of `v0.1.0` so that every figure in the paper can be
regenerated. Results computed with `v0.1.0` are unchanged except where
`v0.1.0` raised an error.

### Fixes

- Alpha complexes: Gudhi can return flat or nearly flat triangles on the convex
  hull, for example for collinear sample points. Their orientation is now
  computed exactly from the float coordinates (orientation 0 if exactly flat)
  instead of raising. Manual filtrations still reject degenerate top simplices.
- Excess curvature: negative values caused by floating-point rounding (at most
  about 1e-15) are clamped to 0. Total curvature of a closed polygon is at least
  2π, so the exact value is never negative. `v0.1.0` rejected these values when
  building landscapes.
- Tendril regression (`examples/tendril_regression/featurize_point_clouds.py`):
  landscapes are computed on the union of the first-layer grid on [0, 1] and
  the higher-layer grid on [0, 0.4], so that both grids are evaluated exactly.
  `v0.1.0` raised an error here. The featurizer now computes only the five
  feature families used in the regression figure; the unused (and slow)
  circularity-complement features were dropped. The regression figure's
  tendril-length x-axis goes to 0.75, since rescaled tendril lengths reach
  about 0.69; the y-axes have extra headroom so the metric boxes do not cover
  points, and both axes share the same tick step.

### Paper figures

- `examples/paper-examples.py` again contains the persistence-forest snapshot
  figure, which `v0.1.0` had lost.
- Tick labels, legends and annotations in all paper figures use at least 8 pt
  at print size. The cycle-representative figure has panel labels (a)-(c). The
  regression figure has no in-plot title. The benchmark figure is drawn at
  0.8 text width.
- `benchmarks/*.csv` contains the timings recorded for the paper; the benchmark
  figure is plotted from them.
