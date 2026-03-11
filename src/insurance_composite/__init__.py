"""
insurance-composite: Composite (spliced) severity regression for insurance pricing.

A composite severity model splits the claim distribution at a threshold into
a body distribution (moderate claims) and a tail distribution (large claims).
This library adds what R packages lack: regression covariates in body, tail,
and threshold parameters.

Quick start
-----------
>>> from insurance_composite import LognormalBurrComposite, LognormalGPDComposite
>>> from insurance_composite import GammaGPDComposite, CompositeSeverityRegressor

Fit without covariates (mode-matching threshold):

>>> model = LognormalBurrComposite(threshold_method="mode_matching")
>>> model.fit(claim_amounts)
>>> model.threshold_
>>> model.plot_fit(claim_amounts)

Fit with covariates:

>>> reg = CompositeSeverityRegressor(
...     composite=LognormalBurrComposite(threshold_method="mode_matching"),
...     feature_cols=["vehicle_age", "driver_age", "region"],
... )
>>> reg.fit(X_train, y_train)
>>> reg.predict_thresholds(X_test)
>>> reg.compute_ilf(X_test, limits=[10_000, 25_000, 50_000, 100_000])
"""

from insurance_composite.distributions import (
    LognormalBody,
    GammaBody,
    GPDTail,
    ParetoTail,
    BurrTail,
)
from insurance_composite.models import (
    LognormalBurrComposite,
    LognormalGPDComposite,
    GammaGPDComposite,
    CompositeSeverityModel,
)
from insurance_composite.regression import CompositeSeverityRegressor
from insurance_composite.diagnostics import (
    quantile_residuals,
    mean_excess_plot,
    density_overlay_plot,
    qq_plot,
)

__version__ = "0.1.0"

__all__ = [
    # Distribution building blocks
    "LognormalBody",
    "GammaBody",
    "GPDTail",
    "ParetoTail",
    "BurrTail",
    # Composite models
    "CompositeSeverityModel",
    "LognormalBurrComposite",
    "LognormalGPDComposite",
    "GammaGPDComposite",
    # Regression
    "CompositeSeverityRegressor",
    # Diagnostics
    "quantile_residuals",
    "mean_excess_plot",
    "density_overlay_plot",
    "qq_plot",
]
