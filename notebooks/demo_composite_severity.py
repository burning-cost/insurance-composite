# Databricks notebook source
# MAGIC %md
# MAGIC # insurance-composite: Full Workflow Demo
# MAGIC
# MAGIC This notebook demonstrates the complete insurance-composite library workflow
# MAGIC on synthetic UK motor bodily injury claim data.
# MAGIC
# MAGIC **Contents:**
# MAGIC 1. Generate synthetic claim data with known composite structure
# MAGIC 2. Fit LognormalGPD with fixed threshold (policy excess as threshold)
# MAGIC 3. Fit LognormalBurr with mode-matching (data-driven threshold)
# MAGIC 4. Fit GammaGPD with profile likelihood threshold
# MAGIC 5. Diagnostics: QQ plot, density overlay, mean excess plot
# MAGIC 6. ILF computation and comparison
# MAGIC 7. Regression with covariates (vehicle group, driver age band)
# MAGIC 8. Per-policyholder threshold prediction

# COMMAND ----------

# MAGIC %pip install -q insurance-composite matplotlib

# COMMAND ----------

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(42)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Synthetic Data: UK Motor BI Claims
# MAGIC
# MAGIC We generate 2,000 motor BI claims from a LognormalBurr composite:
# MAGIC - Body: lognormal, 80% of claims, threshold ~£12,000
# MAGIC - Tail: Burr XII, 20% of large claims
# MAGIC
# MAGIC This mimics a typical UK motor book where:
# MAGIC - Most claims are £500–£10,000 (whiplash, minor injuries)
# MAGIC - ~20% are serious injury with much heavier distribution

# COMMAND ----------

def generate_uk_motor_bi(n=2000, seed=42):
    """
    Synthetic UK motor bodily injury claims.

    True parameters (pounds sterling):
    - Body: Lognormal(mu=8.5, sigma=1.3) truncated at t ~ £12,000
    - Tail: Burr XII(alpha=2.3, delta=1.1, beta=20000)
    - mode-matching: t = beta * [(alpha-1)/(alpha*delta+1)]^{1/delta}
    """
    rng = np.random.default_rng(seed)

    alpha, delta, beta = 2.3, 1.1, 20000.0
    ratio = (alpha - 1.0) / (delta * alpha + 1.0)
    threshold = beta * ratio ** (1.0 / delta)

    sigma = 1.3
    mu = sigma**2 + np.log(threshold)  # mode-matching
    pi = 0.80

    print(f"True threshold (Burr mode): £{threshold:,.0f}")
    print(f"True body params: mu={mu:.3f}, sigma={sigma:.3f}")
    print(f"True tail params: alpha={alpha}, delta={delta}, beta={beta:,.0f}")

    n_body = int(n * pi)
    n_tail = n - n_body

    # Body samples (truncated lognormal)
    y_body = []
    while len(y_body) < n_body:
        batch = stats.lognorm.rvs(s=sigma, scale=np.exp(mu), size=n_body * 4, random_state=rng)
        batch = batch[batch <= threshold]
        y_body.extend(batch[:max(0, n_body - len(y_body))])
    y_body = np.array(y_body[:n_body])

    # Tail samples (Burr XII above threshold)
    y_tail = []
    while len(y_tail) < n_tail:
        u = rng.uniform(size=n_tail * 4)
        S_t = (1.0 + (threshold / beta)**delta) ** (-alpha)
        S_x = u * S_t
        inner = np.maximum(S_x**(-1.0/alpha) - 1.0, 0.0)
        x = beta * inner**(1.0/delta)
        x = x[x > threshold]
        y_tail.extend(x[:max(0, n_tail - len(y_tail))])
    y_tail = np.array(y_tail[:n_tail])

    y = np.concatenate([y_body, y_tail])
    rng.shuffle(y)
    return y, threshold

y, true_threshold = generate_uk_motor_bi()
print(f"\nData summary:")
print(f"  n = {len(y):,}")
print(f"  Mean: £{np.mean(y):,.0f}")
print(f"  Median: £{np.median(y):,.0f}")
print(f"  90th percentile: £{np.percentile(y, 90):,.0f}")
print(f"  99th percentile: £{np.percentile(y, 99):,.0f}")
print(f"  Max: £{np.max(y):,.0f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. LognormalGPD — Fixed Threshold
# MAGIC
# MAGIC Use £15,000 as the threshold (a typical motor BI policy excess level).

# COMMAND ----------

from insurance_composite import LognormalGPDComposite

model_gpd_fixed = LognormalGPDComposite(threshold=15000.0, threshold_method="fixed")
model_gpd_fixed.fit(y)
print(model_gpd_fixed.summary(y))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. LognormalBurr — Mode-Matching
# MAGIC
# MAGIC No threshold to specify. The algorithm learns the threshold from the data.

# COMMAND ----------

from insurance_composite import LognormalBurrComposite

model_burr_mm = LognormalBurrComposite(threshold_method="mode_matching", n_starts=5)
model_burr_mm.fit(y)
print(model_burr_mm.summary(y))
print(f"\nTrue threshold: £{true_threshold:,.0f}")
print(f"Estimated threshold: £{model_burr_mm.threshold_:,.0f}")
print(f"Recovery error: {abs(model_burr_mm.threshold_ - true_threshold)/true_threshold:.1%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. GammaGPD — Profile Likelihood Threshold

# COMMAND ----------

from insurance_composite import GammaGPDComposite

model_gamma_gpd = GammaGPDComposite(
    threshold_method="profile_likelihood",
    threshold_quantile_range=(0.70, 0.92),
)
model_gamma_gpd.fit(y)
print(model_gamma_gpd.summary(y))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Diagnostics

# COMMAND ----------

from insurance_composite.diagnostics import (
    density_overlay_plot,
    qq_plot,
    mean_excess_plot,
    quantile_residuals,
)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Density overlay
density_overlay_plot(model_burr_mm, y, ax=axes[0, 0], title="LognormalBurr (mode-matching)")

# QQ plot
qq_plot(model_burr_mm, y, ax=axes[0, 1], title="Q-Q: LognormalBurr")

# Mean excess plot
mean_excess_plot(y, ax=axes[1, 0])

# Residuals
resid = quantile_residuals(model_burr_mm, y)
axes[1, 1].hist(resid, bins=30, density=True, alpha=0.6, color="steelblue")
x_norm = np.linspace(-4, 4, 200)
from scipy.stats import norm
axes[1, 1].plot(x_norm, norm.pdf(x_norm), "r-", lw=2)
axes[1, 1].set_title("Quantile Residuals (should be N(0,1))")
axes[1, 1].set_xlabel("Residual")

plt.tight_layout()
plt.savefig("/tmp/composite_diagnostics.png", dpi=100, bbox_inches="tight")
plt.show()
print("Diagnostic plots saved.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. ILF Schedule
# MAGIC
# MAGIC Compute Increased Limit Factors at standard motor BI limits.

# COMMAND ----------

basic_limit = 250_000
limits = [50_000, 100_000, 250_000, 500_000, 1_000_000, 2_000_000]

print("Increased Limit Factors (basic limit = £250,000)")
print(f"{'Limit':>15} {'LognormalBurr MM':>18} {'LognormalGPD Fixed':>20} {'GammaGPD Profile':>18}")
print("-" * 75)

for lim in limits:
    ilf_burr = model_burr_mm.ilf(lim, basic_limit)
    ilf_gpd = model_gpd_fixed.ilf(lim, basic_limit)
    ilf_gamma = model_gamma_gpd.ilf(lim, basic_limit)
    print(f"£{lim:>13,} {ilf_burr:>18.4f} {ilf_gpd:>20.4f} {ilf_gamma:>18.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Regression with Covariates
# MAGIC
# MAGIC Generate a dataset where claim severity depends on driver age band.
# MAGIC Older drivers have higher claim severity (Ogden table effect for BI).

# COMMAND ----------

from insurance_composite import CompositeSeverityRegressor

def generate_regression_data(n=800, seed=123):
    """
    Motor BI claims with two covariates:
    - driver_age_young: binary (1 = under 25)
    - vehicle_group: ordinal 1-5 (higher = more powerful)

    log(beta_i) = 9.5 + 0.4 * driver_age_young + 0.2 * (vehicle_group - 3)
    """
    rng = np.random.default_rng(seed)

    driver_young = rng.binomial(1, 0.25, n).astype(float)
    vehicle_grp = rng.integers(1, 6, n).astype(float)

    X = np.column_stack([driver_young, vehicle_grp - 3.0])

    alpha, delta = 2.3, 1.1
    log_beta = 9.5 + 0.4 * driver_young + 0.2 * (vehicle_grp - 3.0)
    beta_arr = np.exp(log_beta)
    sigma = 1.3

    ratio = (alpha - 1.0) / (delta * alpha + 1.0)
    h = ratio ** (1.0 / delta)

    y = np.zeros(n)
    for i in range(n):
        beta_i = beta_arr[i]
        t_i = beta_i * h
        mu_i = sigma**2 + np.log(t_i)

        if rng.random() < 0.80:
            while True:
                v = stats.lognorm.rvs(s=sigma, scale=np.exp(mu_i), random_state=rng)
                if v <= t_i:
                    y[i] = v
                    break
        else:
            while True:
                u = rng.random()
                S_t = (1.0 + (t_i / beta_i)**delta)**(-alpha)
                S_x = u * S_t
                inner = max(S_x**(-1.0/alpha) - 1.0, 0.0)
                y[i] = beta_i * inner**(1.0/delta)
                if y[i] > t_i:
                    break

    return X, y, {"driver_young_coef": 0.4, "vehicle_grp_coef": 0.2}

X_reg, y_reg, true_coefs = generate_regression_data()
print(f"Regression dataset: {len(y_reg):,} observations, {X_reg.shape[1]} covariates")
print(f"True coefficients: driver_young={true_coefs['driver_young_coef']}, vehicle_grp={true_coefs['vehicle_grp_coef']}")

# COMMAND ----------

# Split train/test
n_train = int(0.8 * len(y_reg))
X_train, X_test = X_reg[:n_train], X_reg[n_train:]
y_train, y_test = y_reg[:n_train], y_reg[n_train:]

reg = CompositeSeverityRegressor(
    composite=LognormalBurrComposite(threshold_method="mode_matching"),
    n_starts=3,
)
reg.fit(X_train, y_train)
print(reg.summary())
print(f"\nTrue coefs: {[0.4, 0.2]}")
print(f"Est  coefs: {reg.coef_.tolist()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Per-Policyholder Threshold Predictions

# COMMAND ----------

thresholds_test = reg.predict_thresholds(X_test)

# Profile: young drivers vs older
young_mask = X_test[:, 0] == 1
older_mask = ~young_mask

print("Threshold by driver age:")
print(f"  Young drivers (under 25): median £{np.median(thresholds_test[young_mask]):,.0f}")
print(f"  Older drivers:            median £{np.median(thresholds_test[older_mask]):,.0f}")
print(f"  Ratio: {np.median(thresholds_test[young_mask]) / np.median(thresholds_test[older_mask]):.2f}x")
print(f"  Expected ratio: {np.exp(0.4):.2f}x (from true coefficient)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. ILF by Policyholder Segment

# COMMAND ----------

# Compute ILF for a representative young driver vs typical driver
X_young = np.array([[1.0, 1.0]])   # young driver, vehicle group 4
X_typical = np.array([[0.0, 0.0]]) # older driver, average vehicle

limits = [50_000, 100_000, 250_000, 500_000, 1_000_000]
basic = 250_000.0

ilf_young = reg.compute_ilf(X_young, limits=limits, basic_limit=basic)
ilf_typical = reg.compute_ilf(X_typical, limits=limits, basic_limit=basic)

print("ILF Schedule by Driver Profile (basic limit = £250,000)")
print(f"{'Limit':>12} {'Young Driver':>14} {'Typical Driver':>16}")
print("-" * 45)
for i, lim in enumerate(limits):
    print(f"£{lim:>10,} {ilf_young[0, i]:>14.4f} {ilf_typical[0, i]:>16.4f}")

print("\nNote: Young driver thresholds are higher, meaning more weight in the")
print("tail distribution. This translates to higher ILFs at large limits.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC This demo shows:
# MAGIC
# MAGIC 1. **Mode-matching** automatically finds the splice threshold without user input.
# MAGIC    The estimated threshold was within a few percent of the true value.
# MAGIC
# MAGIC 2. **Regression** captures the covariate-dependent nature of claim severity.
# MAGIC    The estimated coefficients track the true values reasonably well with
# MAGIC    800 observations.
# MAGIC
# MAGIC 3. **Per-policyholder thresholds** mean young drivers (genuinely higher
# MAGIC    severity) get individually calibrated ILF schedules — not a one-size-fits-all
# MAGIC    factor applied after the fact.
# MAGIC
# MAGIC 4. **ILF schedules** are derived directly from the composite model.
# MAGIC    No external table lookup required.
# MAGIC
# MAGIC For UK motor BI pricing, this replaces:
# MAGIC - Fitting a Gamma GLM and applying an ad hoc large loss loading
# MAGIC - Using industry ILF tables that don't reflect your book's mix
# MAGIC - Manual threshold selection via mean excess plot
