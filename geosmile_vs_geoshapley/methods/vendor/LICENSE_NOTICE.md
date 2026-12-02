# Third-party code: GeoShapley

`geoshapley_2024.py` in this directory is the `GeoShapleyExplainer` class from the `geoshapley`
package, PyPI release **0.0.2.2** (2024-04-14) -- the release behind:

> Li, Z. (2024). *A Game Theory Approach to Measuring Spatial Effects in Machine Learning Models.*
> Annals of the American Association of Geographers.

Upstream repository: https://github.com/Ziqi-Li/geoshapley (author: Ziqi Li).

This exact version is kept, verbatim, as a pinned reference implementation: the package's current
PyPI release (0.2.0.0 at the time this module was written) added a tree-explainer game that is a
different observational game from the 2024 kernel explainer this comparison uses, so a plain
`pip install geoshapley` would not reproduce these results.

`geoshapley_2024_fast.py` is this project's own hoisted reimplementation of the same kernel
explainer (not upstream code), written for speed and checked bitwise-equal to the reference
implementation above by `../../tests/test_fast_equivalence.py`.

## License

The `geoshapley` package is distributed under the **MIT License** (per its PyPI package metadata).
See the upstream repository for the full license text and any updates to its terms.
