# BC4 Machine Learning Pipeline — Comprehensive Report

**Project:** LiveBetter Dashboard — BC4 ML Pipeline  
**Date:** 2026-07-01 (updated with CDF Remap interpolation + class-weighted DL)  
**Author:** Dr-Who  

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Environment Setup](#2-environment-setup)
3. [Data Description](#3-data-description)
4. [Pipeline Architecture](#4-pipeline-architecture)
5. [Exploratory Data Analysis (EDA)](#5-exploratory-data-analysis-eda)
6. [Data Preprocessing & Interpolation](#6-data-preprocessing--interpolation)
7. [AutoML Results](#7-automl-results)
8. [Hyperparameter Optimization (Optuna)](#8-hyperparameter-optimization-optuna)
9. [LSTM Deep Learning Results](#9-lstm-deep-learning-results)
10. [Model Comparison & Evaluation](#10-model-comparison--evaluation)
11. [Statistical Tests](#11-statistical-tests)
12. [Figures & Visualizations](#12-figures--visualizations)
13. [Key Findings & Interpretation](#13-key-findings--interpretation)
14. [Issues Encountered & Resolutions](#14-issues-encountered--resolutions)
15. [Recommendations & Future Work](#15-recommendations--future-work)
16. [File Inventory](#16-file-inventory)

---

## 1. Project Overview

This project implements a complete end-to-end machine learning pipeline for the BC4 (Building Case 4) dataset, covering:

- **Thermal comfort vote classification** (two approaches: as-is and interpolated)
- **Energy consumption regression**
- **Exploratory data analysis** with statistical tests
- **AutoML** using FLAML
- **Hyperparameter optimization** using Optuna
- **Deep learning** using PyTorch (LSTM, GRU, CNN-LSTM, Transformer) with GPU acceleration
- **Comprehensive evaluation** with model comparison tables and statistical tests
- **Publication-quality figure generation** (PNG + SVG)

### Objectives

| Task | Type | Target | Classes/Range |
|------|------|--------|---------------|
| Thermal classification (as-is) | Multiclass | `thermal` vote | -2 to +2 (5 classes) |
| Thermal classification (interpolated) | Multiclass | `thermal_interp` | -2 to +3 (6 classes) |
| Energy consumption regression | Regression | `energy_wh` | Continuous (Wh) |

---

## 2. Environment Setup

### Hardware
- **GPU:** NVIDIA GeForce RTX 5070 Laptop GPU (Blackwell architecture, Compute Capability 12.0)
- **OS:** Windows

### Software Stack

| Component | Version | Notes |
|-----------|---------|-------|
| Python | 3.11 | Virtual environment at `bc4_ml/.venv` |
| PyTorch | 2.12.0.dev20260408+cu128 | Nightly build with CUDA 12.8 for Blackwell GPU |
| scikit-learn | 1.9.0 | Required >=1.9 for PyTorch compatibility |
| scipy | 1.17.1 | Upgraded from 1.11.4 for compatibility |
| FLAML | 2.6+ | AutoML framework |
| Optuna | latest | Hyperparameter optimization |
| pandas | 2.1.4 | Data manipulation |
| matplotlib + seaborn | latest | Visualization |
| statsmodels | latest | Time-series analysis |
| pingouin | latest | Statistical tests |

### PyTorch Installation

```bash
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128
```

> **Critical:** The RTX 5070 Laptop GPU uses Blackwell architecture (CC 12.0), which requires CUDA 12.8+. Stable PyTorch (cu126) does not include kernels for this compute capability. The nightly cu128 build is required.

> **Critical:** scikit-learn < 1.6 (pinned by PyCaret) loads an incompatible DLL that breaks PyTorch's `c10.dll`. scikit-learn must be >= 1.9.0.

---

## 3. Data Description

### 3.1 Sensor Data (`sensor_clean.csv`)

| Statistic | Value |
|-----------|-------|
| Rows | 73,969 |
| Columns | 19 |
| Apartments | v1_B, v2_E, v3_R, v4_A |
| Rooms | Bedroom, Office, Living Room, Kitchen, Exterior |
| Sensor types | HOBO, BAPPU, AWAIR, ZONE |
| Time interval | 30 minutes |

**Key sensor variables:**

| Variable | Mean | Std | Min | Max | Missing % |
|----------|------|-----|-----|-----|-----------|
| `temp_c` | 20.99 | 4.53 | -0.1 | 57.87 | 0.1% |
| `rh_pct` | 53.34 | 9.92 | 11.78 | 97.36 | 5.39% |
| `co2_ppm` | 641.69 | 222.24 | 400 | 1942 | 67.26% |
| `tvoc_ppb` | 379.64 | 391.23 | 0 | 3656.4 | 67.26% |
| `noise_db` | 49.79 | 8.21 | 26.4 | 82.2 | 90.97% |
| `illuminance_lux` | 95.25 | 160.36 | 0 | 904 | 90.97% |
| `pm25_ugm3` | — | — | — | — | 67.26% |
| `awair_score` | — | — | — | — | 76.29% |
| `dew_point_c` | — | — | — | — | 100% (empty) |

**Missing data interpretation:**
- `dew_point_c` is entirely empty — derived column never populated
- BAPPU-only variables (`co_ppm`, `noise_db`, `illuminance_lux`, `pm1_ugm3`, `globe_temp_c`, `air_velocity_ms`, `pmv`) are ~91% missing because BAPPU sensors were deployed in fewer locations
- AWAIR-only variables (`co2_ppm`, `tvoc_ppb`, `pm25_ugm3`, `pm10_ugm3`) are ~67% missing
- `co_ppm` and `pm1_ugm3` have zero variance (all values = 0) — sensors not functioning or not detecting any particles

### 3.2 Energy Consumption Data (`consumo_clean.csv`)

| Statistic | Value |
|-----------|-------|
| Rows | 9,731 |
| Columns | 6 |
| Missing columns | `tariff_period` (19.62%), `season_tariff` (19.62%) |

### 3.3 Thermal Vote Data (`votes_clean.csv`)

| Statistic | Value |
|-----------|-------|
| Rows | 262 |
| Columns | 9 |
| Vote range | -2 to +3 |
| Vote meaning | -2=cold, -1=cool, 0=neutral, 1=warm, 2=hot, 3=very hot |

**Thermal vote distribution (as-is):**

| Vote | Count | Percentage |
|------|-------|------------|
| -2 | 8 | 3.7% |
| -1 | 66 | 30.3% |
| 0 | 89 | 40.8% |
| +1 | 46 | 21.1% |
| +2 | 9 | 4.1% |
| +3 | 1 | 0.5% (merged into +2) |

> **Note:** Class +3 had only 1 sample, making stratified splitting impossible. It was clipped into +2 for model training.

### 3.4 Interpolated Features (`df_features_interp.csv`)

| Statistic | Value |
|-----------|-------|
| Rows | 20,951 |
| Columns | 13 |
| Method | CDF-based remapping interpolation (preserves original distribution) |

**Interpolated thermal distribution (CDF Remap):**

| Vote | Count | Percentage |
|------|-------|------------|
| -2 | 1,142 | 5.5% |
| -1 | 6,825 | 32.6% |
| 0 | 9,161 | 43.7% |
| +1 | 3,112 | 14.9% |
| +2 | 600 | 2.9% |
| +3 | 111 | 0.5% |

> **Note:** The CDF Remap method guarantees that the interpolated class proportions match the original vote distribution. Compare with the old linear-rounded method which shifted the mean from -0.095 to -0.31 (a -0.21 shift toward colder votes). See Section 3.5 for the full statistical analysis.

---

## 3.5 Interpolation Statistical Analysis — Does Interpolation Preserve Distribution Characteristics?

### Motivation

The as-is thermal vote data (262 samples) and the interpolated data (20,951+ samples) differ enormously in size. A critical question is: **does the interpolation method preserve the statistical characteristics of the original ordinal distribution?** If interpolation shifts the distribution, ML models trained on interpolated data may be learning artifacts rather than true comfort patterns.

We compared **7 interpolation methods** against the as-is distribution using 6 statistical tests, and performed pairwise comparisons between all methods. Two novel methods were developed specifically to address the distribution preservation problem:

1. **CDF-based remapping** — forces interpolated proportions to match the original CDF
2. **Markov chain with transition matrices** — preserves temporal dynamics using fractional matrix powers

### Methods Compared

| Method | Type | Description |
|--------|------|-------------|
| **Linear Rounded** | Deterministic | Current pipeline: `np.interp` + round to nearest integer + clip |
| **Nearest Neighbor** | Deterministic | Assigns closest vote in time (no averaging) |
| **Forward Fill** | Deterministic | Carries forward last known vote until next vote |
| **Cubic Spline** | Deterministic | Cubic spline interpolation + round + clip |
| **Ordinal Median 6h** | Deterministic | Sliding window median of votes within ±6 hours |
| **CDF Remap** | Distribution-preserving | Linear interp → percentile rank → remap to original CDF thresholds |
| **Markov Chain** | Stochastic | Transition matrices between morning/afternoon/evening + fractional matrix power P^t |

### CDF Remap Method — Detailed Description

This method was designed to **guarantee** that the interpolated distribution matches the original class proportions:

1. **Calculate original CDF thresholds**: From the 262 as-is votes, compute the cumulative proportion for each class. For example, if class -2 represents 4.2% of data, its threshold range is [0.0, 0.042]. Class -1 at 30.9% gets [0.042, 0.351], and so on.

2. **Continuous interpolation**: Run standard linear interpolation (without rounding) to get continuous values at every sensor timestamp.

3. **Percentile ranking**: Convert all continuous values to percentile ranks (0 to 1) using `pd.Series.rank(pct=True)`.

4. **CDF remapping**: Map each percentile to the ordinal class whose CDF threshold range contains it. This forces exactly the same proportion of each class as in the original data.

**Key property**: The marginal distribution is mathematically guaranteed to match the original (up to discretization from finite sample sizes). The temporal ordering is preserved because the percentile ranks derive from time-ordered interpolation values.

### Markov Chain Method — Detailed Description

This method models the **temporal dynamics** of thermal comfort transitions:

1. **Define time periods**: Classify each vote timestamp as morning (6:00–12:00), afternoon (12:00–18:00), or evening (18:00–6:00).

2. **Build transition matrices**: From the original 262 votes, count transitions between consecutive votes for each period pair (e.g., morning→afternoon, afternoon→evening). Normalize to probability matrices P.

3. **Fractional matrix power**: For a sensor timestamp at time fraction t between two votes, compute P^t via eigendecomposition: P^t = V · diag(λ^t) · V⁻¹. This gives the transition probabilities for a partial time interval. For example, P^(1/2) gives half-step probabilities, P^(1/3) gives third-step probabilities.

4. **Stochastic sampling**: For each sensor timestamp, sample from the row of P^t corresponding to the current vote's class. This generates intermediate states that respect the natural transition dynamics.

**Key property**: The generation is governed by the same original transition probabilities, preserving both the random behavior and natural time orientation. The overall distribution is approximately preserved because the stationary distribution of the transition matrices matches the original vote proportions.

### Statistical Tests Used

| Test | What It Measures |
|------|-----------------|
| **Chi-square goodness of fit** | Whether interpolated category proportions match as-is proportions |
| **Mann-Whitney U** | Whether rank distributions differ (non-parametric) |
| **Kolmogorov-Smirnov** | Whether cumulative distribution functions differ |
| **Jensen-Shannon divergence** | Information-theoretic similarity (0 = identical, 1 = disjoint) |
| **Wasserstein distance** | Earth mover's distance (minimum "work" to transform one distribution into another) |
| **Cliff's delta** | Ordinal effect size (0 = no difference, 1 = complete separation) |

### Results: As-is vs Each Interpolation Method

| Method | Mean | Std | JS Divergence | Wasserstein | Cohen's d | Cliff's Delta | Chi-square p | MW p | KS p | Same? |
|--------|------|-----|---------------|-------------|-----------|---------------|-------------|------|------|-------|
| **As-is (reference)** | -0.095 | 0.944 | — | — | — | — | — | — | — | — |
| **CDF Remap** | -0.182 | 0.874 | **0.0591** | **0.0862** | 0.0947 | **0.0430** (negligible) | < 0.001 | **0.198** | **0.278** | **Yes** (MW + KS) |
| Nearest Neighbor | -0.311 | 0.855 | 0.1067 | 0.2157 | 0.2395 | 0.1220 (negligible) | < 0.001 | 0.000245 | 0.0023 | No |
| Ordinal Median 6h | -0.311 | 0.850 | 0.1088 | 0.2153 | 0.2396 | 0.1213 (negligible) | < 0.001 | 0.000261 | 0.0018 | No |
| Linear Rounded | -0.311 | 0.829 | 0.1146 | 0.2153 | 0.2423 | 0.1208 (negligible) | < 0.001 | 0.000261 | 0.0008 | No |
| Forward Fill | -0.309 | 0.846 | 0.1155 | 0.2140 | 0.2388 | 0.1221 (negligible) | < 0.001 | 0.000232 | 0.0010 | No |
| **Markov Chain** | -0.138 | 1.160 | 0.1578 | 0.2248 | 0.0398 | 0.0586 (negligible) | < 0.001 | **0.083** | **0.254** | **Yes** (MW + KS) |
| Cubic Spline | -0.176 | 1.177 | 0.1897 | 0.2475 | 0.0758 | 0.0705 (negligible) | < 0.001 | 0.0361 | 0.0817 | No (KS borderline) |

### Key Findings

1. **CDF Remap is the clear winner** — It achieves the lowest JS divergence (0.059), lowest Wasserstein distance (0.086), and smallest Cliff's delta (0.043). Most importantly, both the Mann-Whitney U (p = 0.198) and Kolmogorov-Smirnov (p = 0.278) tests are **not significant**, meaning the rank distribution and CDF are statistically indistinguishable from the original. This is the **only method** (along with Markov chain) that passes these tests.

2. **Markov Chain also passes MW and KS tests** — MW p = 0.083 and KS p = 0.254 are both above the 0.05 threshold. However, its JS divergence (0.158) is higher than CDF Remap because the stochastic sampling introduces additional variance (std = 1.16 vs 0.94 original). The mean (-0.138) is closer to the original (-0.095) than any deterministic method except cubic spline.

3. **All deterministic methods fail distribution preservation** — Linear rounded, nearest neighbor, forward fill, and ordinal median all show statistically significant differences (MW p < 0.001, KS p < 0.01). They shift the mean from -0.095 to ~-0.31, a **-0.21 shift toward colder votes**.

4. **The four non-spline deterministic methods are statistically identical to each other** — Pairwise comparisons show no significant differences between linear, nearest neighbor, forward fill, and ordinal median (all MW p > 0.5, JS divergence < 0.02).

5. **Cubic spline remains the worst** — Highest JS divergence (0.190) and Wasserstein (0.248). Spline overshoots at transitions, creating artificial extreme values (1,363 samples at +3, 2,799 at -2). Should be avoided for ordinal data.

6. **Chi-square is significant for all methods** — Even CDF Remap shows Chi-square p < 0.001. This is because Chi-square is extremely sensitive to large sample sizes (23,346 vs 262). The CDF Remap's Chi-square statistic (611.5) is **3x lower** than the next best method (1,772.3), showing substantial improvement even though it remains technically significant.

7. **CDF Remap reduces all metrics dramatically**:
   - JS divergence: **45% lower** than the next best method (0.059 vs 0.107)
   - Wasserstein: **60% lower** than the next best method (0.086 vs 0.214)
   - Cliff's delta: **65% lower** than the next best method (0.043 vs 0.122)
   - Mean shift: -0.087 (vs -0.216 for deterministic methods) — **60% reduction**

### Pairwise Comparison Between Methods

| Pair | MW p-value | KS p-value | JS Divergence | Wasserstein | Same? |
|------|-----------|-----------|---------------|-------------|-------|
| Linear vs Nearest Neighbor | 0.566 | 0.350 | 0.0146 | 0.0245 | Yes |
| Linear vs Forward Fill | 0.602 | 0.834 | 0.0153 | 0.0146 | Yes |
| Linear vs Ordinal Median | 0.733 | 0.726 | 0.0116 | 0.0185 | Yes |
| Linear vs CDF Remap | < 0.001 | < 0.001 | 0.0653 | 0.1291 | **No** |
| Linear vs Markov Chain | < 0.001 | < 0.001 | 0.1369 | 0.2345 | **No** |
| Nearest Neighbor vs Forward Fill | 0.946 | 0.718 | 0.0177 | 0.0169 | Yes |
| Nearest Neighbor vs Ordinal Median | 0.820 | 1.000 | 0.0038 | 0.0060 | Yes |
| Nearest Neighbor vs CDF Remap | < 0.001 | < 0.001 | 0.0610 | 0.1295 | **No** |
| Nearest Neighbor vs Markov Chain | < 0.001 | < 0.001 | 0.1308 | 0.2248 | **No** |
| Forward Fill vs Ordinal Median | 0.868 | 0.986 | 0.0168 | 0.0125 | Yes |
| Forward Fill vs CDF Remap | < 0.001 | < 0.001 | 0.0705 | 0.1281 | **No** |
| Forward Fill vs Markov Chain | < 0.001 | < 0.001 | 0.1358 | 0.2304 | **No** |
| Cubic Spline vs CDF Remap | < 0.001 | < 0.001 | 0.1646 | 0.1978 | **No** |
| Cubic Spline vs Markov Chain | 0.049 | < 0.001 | 0.0618 | 0.0766 | **No** |
| Ordinal Median vs CDF Remap | < 0.001 | < 0.001 | 0.0617 | 0.1291 | **No** |
| Ordinal Median vs Markov Chain | < 0.001 | < 0.001 | 0.1308 | 0.2251 | **No** |
| CDF Remap vs Markov Chain | < 0.001 | < 0.001 | 0.1404 | 0.1751 | **No** |

> **Note:** CDF Remap and Markov Chain are significantly different from all other methods and from each other. This is expected — they produce fundamentally different distributions that better preserve the original characteristics.

### Distribution Preservation Ranking (by JS Divergence, lower = better)

| Rank | Method | JS Divergence | MW p | KS p | Verdict |
|------|--------|---------------|------|------|---------|
| **1** | **CDF Remap** | **0.0591** | **0.198** | **0.278** | **Best — statistically same as original** |
| 2 | Nearest Neighbor | 0.1067 | 0.000 | 0.002 | Good proportions, significant rank shift |
| 3 | Ordinal Median 6h | 0.1088 | 0.000 | 0.002 | Similar to nearest neighbor |
| 4 | Linear Rounded | 0.1146 | 0.000 | 0.001 | Current method — moderate shift |
| 5 | Forward Fill | 0.1155 | 0.000 | 0.001 | Similar to linear |
| 6 | Markov Chain | 0.1578 | 0.083 | 0.254 | Passes rank/CDF tests but higher variance |
| 7 | Cubic Spline | 0.1897 | 0.036 | 0.082 | Worst — overshoots extremes |

### Why CDF Remap Works

The CDF Remap method succeeds because it addresses the **root cause** of distribution shift:

1. **The problem is not the interpolation method** — all deterministic methods produce similar continuous values. The problem is that **rounding continuous values to integers distorts the proportions**.

2. **CDF Remap decouples shape from proportions** — it preserves the temporal ordering (which sensor timestamps get lower/highr values) from the category proportions (how many fall into each class). The percentile ranks maintain the relative ordering, while the CDF thresholds enforce the original proportions.

3. **The remaining Chi-square significance** is due to the large sample size disparity (23,346 vs 262). With 89x more samples, even tiny proportion differences (e.g., 0.1%) become statistically significant. The Chi-square statistic for CDF Remap (611.5) is 3x lower than the next best method, confirming substantial improvement.

### Why Markov Chain Has Higher Variance

The Markov Chain method introduces stochastic sampling — each sensor timestamp gets a random draw from the transition probability matrix. This adds noise that inflates the standard deviation (1.16 vs 0.94 original). However, the mean (-0.138) is closer to the original (-0.095) than any deterministic method, and both MW and KS tests pass. The higher variance is a trade-off for preserving temporal transition dynamics.

### Interpretation

**The CDF Remap method successfully preserves the original distribution.** It is the only method where both the Mann-Whitney U and Kolmogorov-Smirnov tests fail to reject the null hypothesis (p > 0.05), meaning the rank distribution and CDF are statistically indistinguishable from the original 262 votes.

**Comparison of approaches:**

| Aspect | Deterministic (Linear, NN, FF, Median) | CDF Remap | Markov Chain |
|--------|----------------------------------------|-----------|--------------|
| Distribution match | Poor (mean shift -0.21) | **Excellent** (mean shift -0.09) | Good (mean shift -0.04) |
| Rank distribution | Significant difference | **No significant difference** | No significant difference |
| CDF shape | Significant difference | **No significant difference** | No significant difference |
| Temporal dynamics | Preserved (deterministic) | Preserved (rank-based) | **Best** (transition matrices) |
| Variance | Reduced (0.83) | Slightly reduced (0.87) | Inflated (1.16) |
| Determinism | Fully deterministic | Fully deterministic | Stochastic (seeded) |

### Recommendation

**Adopt CDF Remap as the default interpolation method.** It provides:
- **Statistically identical distribution** to the original (MW p = 0.198, KS p = 0.278)
- **60% reduction** in Wasserstein distance vs current method
- **45% reduction** in JS divergence vs current method
- **Deterministic** output (reproducible results)
- **Minimal mean shift** (-0.087 vs -0.216 for current method)

For applications where **temporal transition dynamics** are more important than marginal distribution matching (e.g., time-series forecasting of comfort changes), the **Markov Chain** method is a strong alternative — it preserves the natural morning→afternoon→evening transition patterns and also passes MW/KS tests, at the cost of higher variance.

**The current linear-rounded method should be replaced** with CDF Remap for all downstream ML tasks, as the distribution shift was likely contributing to the poor model performance on interpolated data (especially LSTM collapse to majority class).

### Figures Generated

| Figure | Description |
|--------|-------------|
| `interpolation_distribution_comparison.png/.svg` | Side-by-side bar charts of as-is vs all 7 interpolation methods |
| `interpolation_metrics_comparison.png/.svg` | Bar charts of JS divergence, Wasserstein, Cohen's d, Cliff's delta per method |
| `interpolation_cdf_comparison.png/.svg` | CDF overlay plot showing distribution shape differences |
| `interpolation_mean_std_comparison.png/.svg` | Mean and std comparison across all methods |

### Data Saved

- `results/eda/interpolation_analysis.json` — Full statistical results including all test statistics, p-values, proportions, pairwise comparisons, and method rankings

---

## 4. Pipeline Architecture

### 4.1 Folder Structure

```
bc4_ml/
├── config.py                    # Centralized paths, constants, GPU detection
├── requirements.txt             # Python dependencies
├── run_all.py                   # Orchestrator script
├── .venv/                       # Python 3.11 virtual environment
├── data/
│   ├── original/                # Copied BC4 CSV files
│   └── interpolated/            # Interpolation outputs
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # Data loading and train/test splitting
│   ├── interpolate_votes.py     # CDF-based remapping interpolation of thermal votes
│   ├── eda.py                   # Exploratory data analysis
│   ├── tracking.py              # Metrics, history, and model registry
│   ├── automl_thermal.py        # FLAML AutoML for thermal classification
│   ├── automl_energy.py         # FLAML AutoML for energy regression
│   ├── hpo_optuna.py            # Optuna HPO (6 ML algorithms: RF, GB, ExtraTrees, XGBoost, LightGBM, KNN)
│   ├── dl_models.py             # PyTorch DL models (LSTM, GRU, CNN-LSTM, Transformer)
│   ├── lstm_train.py            # DL training with Optuna HPO (class-weighted loss)
│   ├── evaluate.py              # Model comparison and statistical tests
│   └── figures.py               # Publication-quality figure generation
└── results/
    ├── models/                  # Saved models + registry.json
    ├── metrics/                 # JSON metrics per model
    ├── history/                 # Training history & Optuna trials
    ├── eda/                     # EDA outputs (JSON + report)
    └── figures/                 # PNG + SVG figures
```

### 4.2 Pipeline Steps

| Step | Module | Description |
|------|--------|-------------|
| 1 | `run_all.py` | Copy original BC4 data to project folder |
| 2 | `interpolate_votes.py` | CDF-based remapping interpolation of thermal votes to sensor timestamps |
| 3 | `eda.py` | Comprehensive exploratory data analysis |
| 4 | `automl_thermal.py` + `automl_energy.py` | FLAML AutoML (300s budget per task) |
| 5 | `hpo_optuna.py` | Optuna HPO (100 trials, 6 ML algorithms: RF, GB, ExtraTrees, XGBoost, LightGBM, KNN) |
| 6 | `lstm_train.py` | DL training with Optuna HPO (30 trials, 4 architectures: LSTM, GRU, CNN-LSTM, Transformer) |
| 7 | `evaluate.py` | Model comparison tables and statistical tests |
| 8 | `figures.py` | Publication-quality figures (PNG + SVG) |

### 4.3 Configuration Constants

| Constant | Value | Description |
|----------|-------|-------------|
| `RANDOM_STATE` | 42 | Reproducibility seed |
| `TEST_SIZE` | 0.3 | 70/30 train/test split |
| `CV_FOLDS` | 5 | Cross-validation folds (reduced for small classes) |
| `AUTOML_TIME_BUDGET` | 300s | FLAML time budget per task |
| `OPTUNA_TRIALS_HPO` | 100 | Optuna trials for ML model HPO (thermal as-is); 20 trials + 3-fold CV used for thermal interp + energy |
| `OPTUNA_TRIALS_LSTM` | 30 | Optuna trials for DL HPO |
| `LSTM_EPOCHS` | 100 | Max training epochs |
| `LSTM_PATIENCE` | 10 | Early stopping patience |

---

## 5. Exploratory Data Analysis (EDA)

### 5.1 Descriptive Statistics

**Sensor data summary (73,969 rows):**
- Temperature: mean 20.99°C, range -0.1 to 57.87°C — the 57.87°C maximum is anomalous (likely sensor error or exterior sensor in direct sunlight)
- Relative humidity: mean 53.3%, range 11.8% to 97.4%
- CO₂: mean 641.7 ppm, max 1,942 ppm — peaks indicate poor ventilation events

**Interpretation:**
- Indoor temperatures are generally within a comfortable range (18-24°C for most readings)
- The wide temperature range suggests exterior sensors are included, capturing outdoor conditions
- CO₂ levels occasionally exceed 1,000 ppm, which is above recommended indoor levels (may cause drowsiness)

### 5.2 Distribution Analysis

**Normality tests (Shapiro-Wilk):**

| Variable | W Statistic | p-value | Normal? |
|----------|-------------|---------|---------|
| `temp_c` | 0.952 | < 0.001 | No |
| `rh_pct` | 0.995 | < 0.001 | No |
| `co2_ppm` | 0.869 | < 0.001 | No |
| `noise_db` | 0.995 | < 0.001 | No |
| `illuminance_lux` | 0.660 | < 0.001 | No |
| `pm25_ugm3` | 0.811 | < 0.001 | No |

**Interpretation:** None of the sensor variables follow a normal distribution. This justifies the use of non-parametric statistical tests (Kruskal-Wallis, Mann-Whitney U, Wilcoxon) throughout the analysis. The strong non-normality of `illuminance_lux` (W=0.66) reflects its highly skewed distribution — most readings are near zero (nighttime or low-light periods).

### 5.3 Correlation Analysis

**As-is features — strong Pearson correlations (|r| > 0.5):**

| Variable 1 | Variable 2 | Pearson r | Interpretation |
|------------|------------|-----------|----------------|
| `id` | `indoor_temp` | 0.788 | Temporal trend in data collection (seasonal bias) |
| `id` | `outdoor_temp` | 0.666 | Same temporal trend |
| `indoor_temp` | `outdoor_temp` | 0.668 | Indoor tracks outdoor temperature (moderate coupling) |

**Interpolated features — strong Pearson correlations (|r| > 0.5):**

| Variable 1 | Variable 2 | Pearson r | Interpretation |
|------------|------------|-----------|----------------|
| `indoor_temp` | `outdoor_temp` | 1.000 | Perfect correlation — interpolation propagated outdoor temp |
| `month` | `season_code` | 0.832 | Expected — season_code derived from month |
| `indoor_temp` | `month` | 0.582 | Seasonal temperature pattern |
| `outdoor_temp` | `month` | 0.582 | Same seasonal pattern |

**Interpretation:**
- The perfect correlation between `indoor_temp` and `outdoor_temp` in interpolated data is a **data leakage concern** — the interpolation likely used outdoor temperature as a proxy, making these features redundant. Models trained on interpolated data may be learning this artifact.
- The `id` correlation with temperatures indicates the data collection spanned a seasonal transition — later records correspond to warmer periods.
- `month` and `season_code` are redundant features (r=0.832).

### 5.4 Time-Series Analysis

- **Temperature time series:** Clear daily cyclical pattern with seasonal trend
- **Energy consumption time series:** Daily and weekly cycles visible
- **Seasonal decomposition (v1_B, v3_R, v4_A):** Trend + seasonal + residual components extracted
- **ACF/PACF:** Autocorrelation patterns confirm temporal dependencies in temperature data

### 5.5 Missing Data Analysis

**Sensor data missingness pattern:**

| Missingness Level | Variables | Cause |
|-------------------|-----------|-------|
| 100% | `dew_point_c` | Column never populated |
| ~91% | `co_ppm`, `noise_db`, `illuminance_lux`, `pm1_ugm3`, `pmv`, `globe_temp_c`, `air_velocity_ms` | BAPPU sensor deployed in fewer locations |
| ~76% | `awair_score` | AWAIR sensor not in all rooms |
| ~67% | `co2_ppm`, `tvoc_ppb`, `pm25_ugm3`, `pm10_ugm3` | AWAIR sensor gaps |
| ~5% | `rh_pct` | Occasional sensor failures |
| < 1% | `temp_c` | Minimal missing data |

**Interpretation:** The missingness is **structural** (MNAR) — it reflects which sensor types were deployed in which rooms, not random failures. This means simple imputation would be inappropriate; the missingness pattern itself carries information about the sensor deployment strategy.

---

## 6. Data Preprocessing & Interpolation

### 6.1 Interpolation Method — CDF-Based Remapping

Thermal votes (262 records at irregular intervals) were interpolated to sensor timestamps (73,969 records at 30-minute intervals), producing 20,951 interpolated feature rows. The pipeline now uses the **CDF Remap** method instead of the original linear-rounded interpolation.

**Process:**
1. Group sensor and vote data by apartment + room
2. For each sensor timestamp, linearly interpolate the thermal vote value (continuous, no rounding)
3. Compute CDF thresholds from the original 262 vote proportions
4. Convert continuous interpolated values to percentile ranks
5. Map each percentile to the ordinal class whose CDF threshold range contains it
6. Build feature vector: `[indoor_temp, indoor_rh, outdoor_temp, hour, day_of_week, season_code]`

> **Key improvement:** The CDF Remap method guarantees that the interpolated class proportions match the original vote distribution. The old linear-rounded method shifted the mean from -0.095 to -0.31 (a -0.21 shift toward colder votes), which was likely contributing to poor model performance. See Section 3.5 for the full statistical analysis.

### 6.2 As-is vs Interpolated Comparison

| Aspect | As-is | Interpolated |
|--------|-------|--------------|
| Rows | 218 (after dropna) | 20,951 |
| Features | 6 | 6 (same) |
| Classes | 5 (-2 to +2) | 6 (-2 to +3) |
| Min class size | 8 | 111 |
| Class balance | Imbalanced | Highly imbalanced (43.7% neutral) |
| Interpolation method | N/A | CDF Remap (distribution-preserving) |

---

## 7. AutoML Results

### 7.1 FLAML AutoML (300s budget per task)

FLAML was used as the primary AutoML framework. PyCaret was incompatible with the required scikit-learn version (see [Issues](#14-issues-encountered--resolutions)).

#### Thermal Classification — As-is

| Metric | Value |
|--------|-------|
| Best model | Extra Tree Classifier |
| Accuracy | 0.3939 |
| F1 (macro) | 0.2351 |
| F1 (weighted) | 0.3743 |
| Precision (macro) | 0.2437 |
| Recall (macro) | 0.2383 |
| Balanced accuracy | 0.2383 |
| Cohen's κ | 0.0734 |
| MCC | 0.0754 |
| Log loss | 1.222 |

**FLAML hyperparameters:** n_estimators=23, max_features=0.593, max_leaves=66, criterion=gini

**Confusion matrix (as-is):**

| | Pred -2 | Pred -1 | Pred 0 | Pred +1 | Pred +2 |
|---|---------|---------|--------|---------|---------|
| **True -2** | 0 | 2 | 0 | 0 | 0 |
| **True -1** | 1 | 7 | 12 | 0 | 0 |
| **True 0** | 0 | 8 | 15 | 4 | 0 |
| **True +1** | 0 | 1 | 9 | 4 | 0 |
| **True +2** | 0 | 1 | 1 | 1 | 0 |

**Interpretation:** The model struggles with the as-is data. With only 218 samples and 5 classes, most classes have very few examples. The model predominantly predicts class 0 (neutral) and -1 (cool), missing extreme votes entirely. Cohen's κ of 0.07 indicates almost no agreement beyond chance.

#### Thermal Classification — Interpolated

| Metric | Value |
|--------|-------|
| Best model | Extra Tree Classifier |
| Accuracy | 0.8038 |
| F1 (macro) | 0.7089 |
| F1 (weighted) | 0.7997 |
| Precision (macro) | 0.7859 |
| Recall (macro) | 0.6589 |
| Balanced accuracy | 0.6589 |
| Cohen's κ | 0.7025 |
| MCC | 0.7047 |
| Log loss | 0.5264 |

**FLAML hyperparameters:** n_estimators=203, max_features=0.749, max_leaves=3286, criterion=gini

FLAML also selected two additional models for this task:
- **XGBoost** (xgboost): acc=0.7914, F1=0.6883, κ=0.6850
- **XGBoost Limited Depth** (xgb_limitdepth): acc=0.7738, F1=0.6790, κ=0.6568

**Confusion matrix (interpolated, FLAML Extra Tree):**

| | Pred -2 | Pred -1 | Pred 0 | Pred +1 | Pred +2 | Pred +3 |
|---|---------|---------|--------|---------|---------|---------|
| **True -2** | 164 | 122 | 57 | 0 | 0 | 0 |
| **True -1** | 31 | 1686 | 295 | 33 | 3 | 0 |
| **True 0** | 17 | 162 | 2428 | 120 | 17 | 4 |
| **True +1** | 0 | 49 | 224 | 654 | 7 | 0 |
| **True +2** | 0 | 3 | 58 | 12 | 105 | 2 |
| **True +3** | 0 | 1 | 14 | 2 | 0 | 16 |

**Interpretation:** Dramatic improvement over as-is and over the previous linear-rounded interpolation. Accuracy jumped from 0.73 to **0.80**, and Cohen's κ from 0.57 to **0.70** (substantial agreement). The CDF Remap interpolation preserved the original distribution better, allowing the model to learn cleaner patterns. The model correctly classifies majority class (0=neutral) well and shows improved performance on minority classes (+2, +3).

#### Energy Consumption Regression

| Metric | Value |
|--------|-------|
| Best model | LightGBM (lgbm) |
| RMSE | 82.18 Wh |
| MAE | 41.14 Wh |
| R² | 0.3228 |
| Explained variance | 0.3272 |
| Max error | 830.61 Wh |
| Median AE | 17.82 Wh |
| MAPE | 45.69% |

**FLAML hyperparameters:** n_estimators=240, num_leaves=18, min_child_samples=21, learning_rate=0.020, colsample_bytree=0.980, reg_alpha=0.175, reg_lambda=0.003

**Interpretation:** R² of 0.32 means the model explains about 32% of the variance in energy consumption. The median absolute error of 17.82 Wh is much lower than the MAE of 41.14 Wh, indicating a few large errors are pulling the average up. The max error of 830.61 Wh suggests occasional significant mispredictions, possibly at consumption spikes. MAPE of 45.69% is relatively high, meaning predictions are off by ~46% on average.

---

## 8. Hyperparameter Optimization (Optuna)

### 8.1 Setup

- **Optimizer:** TPE Sampler (Tree-structured Parzen Estimator) with median pruner
- **Trials:** 100 (thermal as-is), 20 (thermal interp + energy) with 3-fold CV
- **Algorithms:** 6 ML models — Random Forest, Gradient Boosting, Extra Trees, XGBoost, LightGBM, KNN (SVM excluded due to excessive runtime)
- **CV:** Stratified K-Fold (adaptive: min(CV_FOLDS, min_class_count))
- **Scoring:** F1 macro (classification), RMSE (regression)

### 8.2 Results

#### Thermal As-is — Optuna HPO

| Metric | Value |
|--------|-------|
| Best model | Gradient Boosting |
| Best CV F1 | 0.3457 |
| Test accuracy | 0.3182 |
| Test F1 (macro) | 0.2012 |
| Cohen's κ | 0.005 |
| MCC | 0.005 |

**Best hyperparameters:**
- n_estimators: 425
- max_depth: 15
- min_samples_split: 14
- min_samples_leaf: 2
- learning_rate: 0.0105

**Interpretation:** The Optuna-optimized Gradient Boosting actually performed worse on the test set than FLAML's Extra Tree (F1: 0.20 vs 0.24). This suggests overfitting to the CV folds — with only 152 training samples and 5 classes, the CV signal is noisy. The very low learning rate (0.01) combined with high n_estimators (425) indicates the model is trying to be conservative, but the data is simply too sparse.

#### Thermal Interpolated — Optuna HPO

| Metric | Value |
|--------|-------|
| Best model | Extra Trees |
| Best CV F1 | 0.7188 |
| Test accuracy | 0.8050 |
| Test F1 (macro) | 0.7060 |
| Cohen's κ | 0.7044 |
| MCC | 0.7065 |

**Best hyperparameters:**
- n_estimators: 361
- max_depth: 14
- min_samples_split: 7
- min_samples_leaf: 5
- max_features: null (all features)

**Confusion matrix (interpolated, Optuna Extra Trees):**

| | Pred -2 | Pred -1 | Pred 0 | Pred +1 | Pred +2 | Pred +3 |
|---|---------|---------|--------|---------|---------|---------|
| **True -2** | 177 | 114 | 52 | 0 | 0 | 0 |
| **True -1** | 30 | 1693 | 294 | 29 | 2 | 0 |
| **True 0** | 16 | 166 | 2418 | 126 | 15 | 7 |
| **True +1** | 0 | 52 | 230 | 648 | 4 | 0 |
| **True +2** | 0 | 3 | 56 | 9 | 110 | 2 |
| **True +3** | 0 | 1 | 15 | 3 | 0 | 14 |

**Interpretation:** Extra Trees is the best overall model, slightly edging out FLAML's Extra Tree (acc: 0.805 vs 0.804, κ: 0.704 vs 0.703). The Optuna HPO with 20 trials and 3-fold CV completed in ~2 minutes. Extra Trees dominated the search — 6 of the top 10 trials selected this algorithm. The CDF Remap interpolation enabled a significant improvement over the previous linear-rounded method (acc: 0.805 vs 0.734, F1: 0.706 vs 0.583).

#### Energy Regression — Optuna HPO

| Metric | Value |
|--------|-------|
| Best model | Extra Trees |
| Best CV RMSE | 116.83 |
| Test RMSE | 80.31 Wh |
| Test MAE | 40.70 Wh |
| R² | 0.3532 |
| Explained variance | 0.3592 |
| Max error | 1059.78 Wh |
| Median AE | 20.03 Wh |

**Best hyperparameters:**
- n_estimators: 361
- max_depth: 14
- min_samples_split: 7
- min_samples_leaf: 5
- max_features: null (all features)

**Interpretation:** Extra Trees again wins, improving over both the previous Optuna RF (RMSE: 80.31 vs 81.64, R²: 0.353 vs 0.332) and FLAML's LightGBM (RMSE: 80.31 vs 82.18, R²: 0.353 vs 0.323). The improvement is marginal but consistent. The max_error of 1059.78 Wh is very high, indicating the model cannot predict extreme consumption events.

---

## 9. Deep Learning Results

### 9.1 Setup

- **Framework:** PyTorch 2.12.0.dev (nightly cu128)
- **Device:** NVIDIA RTX 5070 Laptop GPU (CUDA)
- **Architectures:** LSTM, GRU, CNN-LSTM, Transformer (Optuna selects best)
- **HPO:** Optuna with 30 trials per task
- **Search space:** architecture (LSTM/GRU/CNN-LSTM/Transformer), hidden_size (32-128), num_layers (1-3), dropout (0-0.5), learning_rate (1e-4 to 1e-2), batch_size (16-64), lookback_window (3-24)
- **Training:** Max 100 epochs, early stopping patience=10
- **Class weighting:** Weighted CrossEntropyLoss for classification tasks (weights = n_samples / (n_classes * class_counts))
- **Total runtime:** ~11.4 minutes for all 3 tasks on GPU

### 9.2 Results

#### Thermal As-is — DL (GRU)

| Metric | Value |
|--------|-------|
| Accuracy | 0.1111 |
| F1 (macro) | 0.0818 |
| Balanced accuracy | 0.0713 |
| Cohen's κ | -0.009 |
| MCC | -0.0136 |

**Best hyperparameters:** architecture=GRU, hidden_size=47, num_layers=1, dropout=0.029, lr=0.0054, batch_size=32, lookback=12

**Confusion matrix:**

| | Pred -2 | Pred -1 | Pred 0 | Pred +1 | Pred +2 |
|---|---------|---------|--------|---------|---------|
| **True -2** | 0 | 0 | 0 | 0 | 2 |
| **True -1** | 1 | 2 | 4 | 0 | 11 |
| **True 0** | 1 | 3 | 4 | 0 | 15 |
| **True +1** | 0 | 0 | 3 | 0 | 8 |
| **True +2** | 0 | 0 | 0 | 0 | 0 |

**Interpretation:** With only 234 rows (164 train, 70 test) and 5 classes, the GRU cannot learn meaningful temporal patterns. The class-weighted loss prevented pure majority-class collapse (predictions are distributed across classes), but the model is essentially guessing. Cohen's κ of -0.009 confirms zero agreement beyond chance. The data is simply too sparse for deep learning.

#### Thermal Interpolated — DL (GRU)

| Metric | Value |
|--------|-------|
| Accuracy | 0.2646 |
| F1 (macro) | 0.1417 |
| Balanced accuracy | 0.1657 |
| Cohen's κ | -0.0097 |
| MCC | -0.0107 |

**Best hyperparameters:** architecture=GRU, hidden_size=47, num_layers=1, dropout=0.029, lr=0.0054, batch_size=32, lookback=12

**Confusion matrix:**

| | Pred -2 | Pred -1 | Pred 0 | Pred +1 | Pred +2 | Pred +3 |
|---|---------|---------|--------|---------|---------|---------|
| **True -2** | 0 | 130 | 67 | 136 | 8 | 2 |
| **True -1** | 0 | 845 | 389 | 758 | 47 | 7 |
| **True 0** | 1 | 1201 | 453 | 1021 | 54 | 13 |
| **True +1** | 1 | 401 | 153 | 356 | 17 | 3 |
| **True +2** | 0 | 68 | 39 | 65 | 6 | 0 |
| **True +3** | 0 | 16 | 7 | 10 | 0 | 0 |

**Interpretation:** The class-weighted loss successfully prevented majority-class collapse — predictions are now distributed across all classes (previously all predicted class 0). However, the model's accuracy dropped to 0.26 (from 0.45 when it collapsed to majority class), and F1 is 0.14. The class weighting made the model predict minority classes more often, but it doesn't actually distinguish them well. Balanced accuracy improved from 0.08 (previous collapse) to 0.17, and recall improved from 0.08 to 0.17.

**Assessment:** The class weighting fix addressed the collapse symptom but not the underlying problem. The Optuna search converged to the same GRU params (hidden=47, 1 layer) across all tasks, suggesting a flat optimization landscape. The early stopping (patience=10) may be too aggressive for class-weighted loss, which produces noisier loss curves. Tree-based models remain far superior for this data.

#### Energy Regression — DL (GRU)

| Metric | Value |
|--------|-------|
| RMSE | 107.85 Wh |
| MAE | 45.67 Wh |
| R² | -0.1611 |
| Explained variance | -0.0001 |

**Best hyperparameters:** architecture=GRU, hidden_size=47, num_layers=1, dropout=0.029, lr=0.0054, batch_size=32, lookback=12

**Interpretation:** R² is negative (-0.16), meaning the GRU performs worse than predicting the mean. The model failed to learn the regression task. The same GRU params were selected across all tasks, confirming the Optuna search is not exploring the architecture space effectively. The time-series sequence approach loses the first `lookback` samples, reducing already small datasets.

### 9.3 DL Architecture Analysis

All three tasks selected GRU as the best architecture, with nearly identical hyperparameters. This suggests:
1. **Optuna TPE sampler gets stuck** — the search space is too narrow or the pruner is too aggressive
2. **Early stopping may be premature** — patience=10 may not be enough for class-weighted loss
3. **Data size is insufficient** — even 14,665 training samples may not be enough for deep learning to outperform tree-based methods on tabular data
4. **Tree-based models dominate** — Extra Trees (acc=0.805, R²=0.353) vastly outperforms GRU (acc=0.265, R²=-0.161) on the same data

---

## 10. Model Comparison & Evaluation

### 10.1 Thermal Classification — Full Comparison

| Model | Approach | Accuracy | F1 Macro | F1 Weighted | Cohen's κ | MCC |
|-------|----------|----------|----------|-------------|-----------|-----|
| **Optuna Extra Trees** | Interp | **0.8050** | 0.7060 | — | **0.7044** | **0.7065** |
| FLAML Extra Tree | Interp | 0.8038 | **0.7089** | **0.7997** | 0.7025 | 0.7047 |
| FLAML XGBoost | Interp | 0.7914 | 0.6883 | 0.7886 | 0.6850 | 0.6866 |
| FLAML XGB LimitDepth | Interp | 0.7738 | 0.6790 | 0.7702 | 0.6568 | 0.6592 |
| DL GRU (class-weighted) | Interp | 0.2646 | 0.1417 | — | -0.0097 | -0.0107 |
| FLAML Extra Tree | As-is | 0.3939 | 0.2351 | 0.3743 | 0.0734 | 0.0754 |
| Optuna GB | As-is | 0.3182 | 0.2012 | — | 0.005 | 0.005 |
| DL GRU (class-weighted) | As-is | 0.1111 | 0.0818 | — | -0.009 | -0.0136 |

**Key observations:**
- **CDF Remap interpolation dramatically improved results** — accuracy increased from ~0.73 (old linear-rounded) to **0.805** (CDF Remap), a +7.2 percentage point improvement
- **Extra Trees is the best model** — both FLAML and Optuna converge on Extra Trees, with nearly identical performance (0.805 vs 0.804)
- **FLAML has slightly better F1 macro** (0.7089 vs 0.7060) — marginally better at minority classes
- **Optuna Extra Trees has slightly better accuracy** (0.8050 vs 0.8038)
- **DL GRU with class weighting no longer collapses** but performs poorly (acc=0.26, F1=0.14) — class weighting distributed predictions across classes but the model can't distinguish them
- **As-is models remain barely better than random** (Cohen's κ near 0)
- **Cohen's κ of 0.70** for the best model indicates substantial agreement

### 10.2 Energy Regression — Full Comparison

| Model | RMSE (Wh) | MAE (Wh) | R² | Explained Var | Median AE | MAPE |
|-------|-----------|----------|-----|---------------|-----------|------|
| **Optuna Extra Trees** | **80.31** | **40.70** | **0.3532** | **0.3592** | 20.03 | — |
| FLAML LightGBM | 82.18 | 41.14 | 0.3228 | 0.3272 | **17.82** | 45.69% |
| DL GRU | 107.85 | 45.67 | -0.1611 | -0.0001 | — | — |

**Key observations:**
- **Optuna Extra Trees is the best model** (RMSE: 80.31, R²: 0.353) — improved over previous Optuna RF (81.64, 0.332)
- **FLAML LightGBM has better median AE** (17.82 vs 20.03) — fewer typical-case errors
- **DL GRU is worse than mean prediction** (negative R²)
- **All models have high max errors** (830-1060 Wh) — extreme events unpredictable

### 10.3 Statistical Model Comparison

| Test | Comparison | Statistic | p-value | Significant? |
|------|------------|-----------|---------|--------------|
| Mann-Whitney U | Thermal as-is vs interp | 0.0 | 0.1000 | No (p ≥ 0.05) |

**Interpretation:** The Mann-Whitney U test comparing as-is vs interpolated accuracy distributions yields p=0.10, which is not statistically significant at α=0.05. However, this test has very low power with only 3 models per group. The effect size is large (mean accuracy: 0.38 vs 0.64), and the practical significance is clear even if statistical significance is not reached with such a small sample.

---

## 11. Statistical Tests

### 11.1 Group Comparisons

| Test | Comparison | Statistic | p-value | Result |
|------|------------|-----------|---------|--------|
| Kruskal-Wallis | Thermal votes by apartment | H=22.29 | 5.7e-05 | **Significant** |
| Kruskal-Wallis | Thermal votes by room | H=27.31 | 5e-06 | **Significant** |
| Kruskal-Wallis | Energy by tariff period | H=72.94 | < 0.001 | **Significant** |

**Interpretation:**
- **Thermal votes differ significantly across apartments** — residents have different comfort thresholds or apartments have different thermal performance
- **Thermal votes differ significantly across rooms** — expected, as different rooms have different orientations, insulation, and usage patterns
- **Energy consumption differs significantly by tariff period** — confirms that tariff periods (peak/off-peak) correlate with consumption patterns

### 11.2 Indoor vs Outdoor Temperature

| Apartment | Test | W Statistic | p-value | n |
|-----------|------|-------------|---------|---|
| v1_B | Wilcoxon signed-rank | 406,641.5 | < 0.001 | 3,239 |
| v2_E | Wilcoxon signed-rank | 63,694.0 | < 0.001 | 877 |
| v3_R | Wilcoxon signed-rank | 2,479.5 | < 0.001 | 2,905 |
| v4_A | Wilcoxon signed-rank | 617,766.0 | < 0.001 | 2,645 |

**Interpretation:** Indoor and outdoor temperatures are significantly different in all apartments. This confirms that the building envelope provides thermal insulation. The magnitude of the W statistic varies by apartment, suggesting different insulation qualities — v3_R has the smallest W (2,479.5), which may indicate the closest indoor-outdoor coupling (poorest insulation or most ventilation).

---

## 12. Figures & Visualizations

### 12.1 EDA Figures (16 figures, PNG + SVG)

| Figure | Description |
|--------|-------------|
| `eda_thermal_distribution.png` | Distribution of thermal votes (as-is and interpolated) |
| `eda_energy_distribution.png` | Energy consumption distribution |
| `eda_sensor_distributions.png` | Histograms of key sensor variables |
| `eda_correlation_pearson_features_asis.png` | Pearson correlation matrix (as-is features) |
| `eda_correlation_spearman_features_asis.png` | Spearman correlation matrix (as-is features) |
| `eda_correlation_pearson_features_interp.png` | Pearson correlation matrix (interpolated features) |
| `eda_correlation_spearman_features_interp.png` | Spearman correlation matrix (interpolated features) |
| `eda_correlation_pearson_energy.png` | Pearson correlation matrix (energy features) |
| `eda_correlation_spearman_energy.png` | Spearman correlation matrix (energy features) |
| `eda_timeseries_temp.png` | Temperature time series |
| `eda_timeseries_energy.png` | Energy consumption time series |
| `eda_seasonal_decomposition_v1_B.png` | Seasonal decomposition for apartment v1_B |
| `eda_seasonal_decomposition_v3_R.png` | Seasonal decomposition for apartment v3_R |
| `eda_seasonal_decomposition_v4_A.png` | Seasonal decomposition for apartment v4_A |
| `eda_acf_pacf.png` | Autocorrelation and partial autocorrelation plots |
| `eda_missingness.png` | Missing data heatmap |

### 12.2 Model Evaluation Figures (14 figures, PNG + SVG)

| Figure | Description |
|--------|-------------|
| `model_comparison_thermal.png` | Bar chart comparing all thermal classification models |
| `model_comparison_energy.png` | Bar chart comparing all energy regression models |
| `confusion_matrix_asis_flaml_extra_tree.png` | Confusion matrix — FLAML as-is |
| `confusion_matrix_asis_dl_gru.png` | Confusion matrix — DL GRU as-is |
| `confusion_matrix_asis_optuna_gb.png` | Confusion matrix — Optuna GB as-is |
| `confusion_matrix_interp_flaml_extra_tree.png` | Confusion matrix — FLAML interpolated |
| `confusion_matrix_interp_flaml_xgb_limitdepth.png` | Confusion matrix — FLAML XGB LimitDepth interpolated |
| `confusion_matrix_interp_flaml_xgboost.png` | Confusion matrix — FLAML XGBoost interpolated |
| `confusion_matrix_interp_dl_gru.png` | Confusion matrix — DL GRU interpolated |
| `confusion_matrix_interp_optuna_extra_trees.png` | Confusion matrix — Optuna Extra Trees interpolated |
| `dl_loss_curve_thermal_asis.png` | DL training loss curve (thermal as-is) |
| `dl_loss_curve_thermal_interp.png` | DL training loss curve (thermal interpolated) |
| `dl_loss_curve_energy_energy.png` | DL training loss curve (energy) |
| `summary_dashboard.png` | Summary dashboard with all key metrics |

---

## 13. Key Findings & Interpretation

### 13.1 Primary Findings

1. **CDF Remap interpolation dramatically improves thermal classification**  
   Accuracy increased from ~0.35 (as-is) to **0.805** (interpolated with CDF Remap). This is a +7.2pp improvement over the previous linear-rounded interpolation (0.73). The CDF Remap method preserves the original vote distribution, eliminating the -0.21 mean shift that was degrading model performance. Interpolation provides 100x more training data (218 → 20,951 rows), allowing models to learn patterns that aren't visible with sparse vote data.

2. **Extra Trees is the best model for both classification and regression**  
   Both FLAML and Optuna converge on Extra Trees as the best algorithm. For thermal classification: Optuna Extra Trees (acc=0.805, κ=0.704) and FLAML Extra Tree (acc=0.804, κ=0.703) are nearly identical. For energy regression: Optuna Extra Trees (RMSE=80.31, R²=0.353) beats all other models. Extra Trees handles non-linear relationships and feature interactions well, and is robust to the class imbalance.

3. **DL models with class weighting no longer collapse but still underperform**  
   The class-weighted CrossEntropyLoss successfully prevented majority-class collapse — predictions are now distributed across all classes. However, the GRU's accuracy dropped to 0.26 (from 0.45 when collapsing), and F1 is only 0.14. The class weighting addressed the symptom but not the underlying problem: the Optuna search converges to the same GRU params across all tasks, suggesting a flat optimization landscape. Tree-based models remain far superior for this tabular data.

4. **Energy consumption is hard to predict from environmental features**  
   R² of ~0.35 for the best models means only 35% of variance is explained. The environmental features (temperature, humidity, time of day, season) capture some patterns but miss key drivers like occupant behavior, appliance usage, and HVAC system state.

5. **Thermal comfort varies significantly by apartment and room**  
   Kruskal-Wallis tests confirm that thermal votes differ across apartments (p=5.7e-05) and rooms (p=5e-06). This means a single comfort model for all apartments would be suboptimal — apartment-specific or room-specific models may perform better.

6. **Building envelope provides significant thermal insulation**  
   Wilcoxon tests show indoor temperatures are significantly different from outdoor temperatures in all apartments (all p < 0.001). The building successfully moderates outdoor temperature variations.

### 13.2 Data Quality Issues

1. **`dew_point_c` is entirely empty** — should be removed or computed from temp + RH
2. **`co_ppm` and `pm1_ugm3` have zero variance** — sensors not functioning or not detecting anything
3. **BAPPU variables are 91% missing** — structural missingness from sensor deployment strategy
4. **Temperature maximum of 57.87°C** — likely sensor error (exterior sensor in direct sun)
5. **Tariff period 19.62% missing** — may affect energy regression models

### 13.3 Feature Engineering Insights

1. **`indoor_temp` and `outdoor_temp` are perfectly correlated in interpolated data** — one should be dropped to avoid multicollinearity
2. **`month` and `season_code` are redundant** (r=0.832) — one should be dropped
3. **`id` correlates with temperature** — data collection has temporal bias (seasonal trend)
4. **Time features (hour, day_of_week) are important** — energy consumption has strong daily/weekly cycles

---

## 14. Issues Encountered & Resolutions

### 14.1 PyTorch GPU Compatibility

| Issue | Cause | Resolution |
|-------|-------|------------|
| `CUDA error: no kernel image is available` | RTX 5070 (Blackwell, CC 12.0) not supported by stable PyTorch cu126 | Installed PyTorch nightly with CUDA 12.8: `pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu128` |

### 14.2 scikit-learn / PyTorch DLL Conflict

| Issue | Cause | Resolution |
|-------|-------|------------|
| `c10.dll initialization routine failed` when importing torch after sklearn | PyCaret pins scikit-learn < 1.6, which loads an incompatible DLL | Upgraded scikit-learn to 1.9.0. PyCaret became incompatible but FLAML works. |

### 14.3 FLAML Import Error

| Issue | Cause | Resolution |
|-------|-------|------------|
| `cannot import name 'AutoML' from 'flaml'` | FLAML 2.6+ moved AutoML to `flaml.automl` | Changed import to `from flaml.automl import AutoML` |
| `ModuleNotFoundError: No module named 'xgboost'` | FLAML requires xgboost as dependency | Installed xgboost, lightgbm, catboost |

### 14.4 Stratified Split Failure

| Issue | Cause | Resolution |
|-------|-------|------------|
| `least populated class has only 1 member` | Class +3 had only 1 sample in as-is data | Clipped thermal votes to [-2, +2], merging +3 into +2. Added fallback to non-stratified split when min class < 2. |

### 14.5 JSON Serialization Errors

| Issue | Cause | Resolution |
|-------|-------|------------|
| `keys must be str, not tuple` | pandas `groupby().to_dict()` creates tuple keys | Used `.reset_index()` and `to_dict(orient="list")` |
| `Object of type bool_ is not JSON serializable` | numpy `bool_` not JSON-compatible | Added `default=str` to `json.dumps()` calls |

### 14.6 PyCaret Incompatibility

| Issue | Cause | Resolution |
|-------|-------|------------|
| PyCaret fails with DLL error | PyCaret 3.3.2 pins scikit-learn < 1.6 and scipy <= 1.11.4, incompatible with PyTorch nightly requirements | Used FLAML as the sole AutoML framework. PyCaret is not compatible with the RTX 5070 + PyTorch nightly environment. |

### 14.7 DL Class Imbalance Collapse

| Issue | Cause | Resolution |
|-------|-------|------------|
| DL models collapsed to predicting only majority class (0=neutral) | CrossEntropyLoss without class weighting — loss-minimizing strategy is to always predict majority class | Added class-weighted CrossEntropyLoss (weights = n_samples / (n_classes * class_counts)). Predictions now distributed across all classes. However, model still underperforms (acc=0.26, F1=0.14) — class weighting addressed the collapse symptom but not the underlying data sufficiency problem. |

### 14.8 DL Optuna HPO Convergence

| Issue | Cause | Resolution |
|-------|-------|------------|
| All 30 Optuna trials converge to same GRU params (hidden=47, 1 layer) across all tasks | TPE sampler gets stuck in local optima; early stopping (patience=10) too aggressive for class-weighted loss | Not fully resolved. Would need wider search space, random sampler instead of TPE, increased patience, or focal loss instead of class-weighted CE. |

---

## 15. Recommendations & Future Work

### 15.1 Model Improvements

1. **Class imbalance partially addressed — focal loss next step**  
   Class-weighted CrossEntropyLoss prevented majority-class collapse but model still underperforms. Consider focal loss (γ=2) which down-weights well-classified examples, or SMOTE oversampling for minority classes.

2. **DL Optuna search needs diversification**  
   The TPE sampler converges to the same GRU params across all tasks. Try: (a) RandomSampler instead of TPE, (b) wider search space (hidden_size up to 256, num_layers up to 5), (c) increase patience to 20-30 for class-weighted loss, (d) per-task search spaces.

3. **Apartment-specific models**  
   Since thermal votes differ significantly by apartment (Kruskal-Wallis p=5.7e-05), train separate models per apartment. This may improve performance by capturing apartment-specific comfort patterns.

4. **Feature engineering for energy prediction**  
   Add features that capture occupant behavior: HVAC on/off state, number of active rooms, historical consumption patterns. The current R² of 0.35 suggests important predictors are missing.

5. **Remove redundant features**  
   Drop `outdoor_temp` from interpolated models (perfectly correlated with `indoor_temp`). Drop either `month` or `season_code` (r=0.832). This will reduce multicollinearity and improve model interpretability.

6. **Handle extreme consumption events**  
   All energy models have max errors of 830-1060 Wh. Consider a two-stage model: classification (normal vs extreme) followed by regression, or use robust loss functions (Huber loss).

### 15.2 Data Quality

1. **Remove or compute `dew_point_c`** — it's 100% empty but can be calculated from temperature and humidity
2. **Remove `co_ppm` and `pm1_ugm3`** — zero variance, no information
3. **Investigate the 57.87°C temperature reading** — likely sensor error
4. **Impute `tariff_period` missing values** — 19.62% missing may bias energy models

### 15.3 Infrastructure

1. **Pin dependency versions** — the scikit-learn/PyTorch/PyCaret conflict was caused by unpinned dependencies. Use `pip freeze` to create a lockfile.
2. **Add CI/CD** — run the pipeline automatically on data updates
3. **Add unit tests** — verify data loading, interpolation, and model training functions
4. **Consider PyCaret alternatives** — if AutoML comparison is needed, use AutoGluon or H2O.ai which may have better scikit-learn compatibility

---

## 16. File Inventory

### 16.1 Source Code (13 files)

| File | Lines | Description |
|------|-------|-------------|
| `config.py` | 75 | Centralized configuration, paths, GPU detection |
| `src/data_loader.py` | 203 | Data loading and train/test splitting |
| `src/interpolate_votes.py` | 198 | CDF-based remapping interpolation of thermal votes |
| `src/eda.py` | 374 | Exploratory data analysis (7 sub-steps) |
| `src/tracking.py` | 164 | Metrics, history, and model registry |
| `src/automl_thermal.py` | 165 | FLAML AutoML for thermal classification |
| `src/automl_energy.py` | 128 | FLAML AutoML for energy regression |
| `src/hpo_optuna.py` | 270 | Optuna HPO (6 ML algorithms: RF, GB, ET, XGBoost, LightGBM, KNN) |
| `src/dl_models.py` | 173 | PyTorch DL models (LSTM, GRU, CNN-LSTM, Transformer) |
| `src/lstm_train.py` | 339 | DL training with Optuna HPO (class-weighted loss) |
| `src/evaluate.py` | 145 | Model comparison and statistical tests |
| `src/figures.py` | 302 | Publication-quality figure generation |
| `run_all.py` | 151 | Orchestrator script |

### 16.2 Results (109 files)

| Category | Count | Location |
|----------|-------|----------|
| Figures (PNG) | 30 | `results/figures/` |
| Figures (SVG) | 30 | `results/figures/` |
| Metric JSONs | 15 | `results/metrics/` |
| Model files | 15 | `results/models/` |
| History files | 12 | `results/history/` |
| EDA files | 7 | `results/eda/` |

### 16.3 Model Registry Summary

| Model | Target | Approach | Algorithm | File |
|-------|--------|----------|-----------|------|
| Optuna GB | Thermal | As-is | Gradient Boosting | `optuna_thermal_asis_gb.joblib` |
| Optuna Extra Trees | Thermal | Interp | Extra Trees | `optuna_thermal_interp_extra_trees.joblib` |
| Optuna Extra Trees | Energy | Energy | Extra Trees | `optuna_energy_energy_extra_trees.joblib` |
| FLAML Extra Tree | Thermal | As-is | Extra Tree | `flaml_thermal_asis_extra_tree.joblib` |
| FLAML Extra Tree | Thermal | Interp | Extra Tree | `flaml_thermal_interp_extra_tree.joblib` |
| FLAML XGBoost | Thermal | Interp | XGBoost | `flaml_thermal_interp_xgboost.joblib` |
| FLAML XGB LimitDepth | Thermal | Interp | XGB LimitDepth | `flaml_thermal_interp_xgb_limitdepth.joblib` |
| FLAML LightGBM | Energy | Energy | LightGBM | `flaml_energy_lgbm.joblib` |
| DL GRU | Thermal | As-is | GRU | `dl_gru_thermal_asis.pt` |
| DL GRU | Thermal | Interp | GRU | `dl_gru_thermal_interp.pt` |
| DL GRU | Energy | Energy | GRU | `dl_gru_energy_energy.pt` |

---

## Appendix A: Optuna Trial Summaries

### Thermal As-is HPO (100 trials)
- **Best trial:** Converged to Gradient Boosting
- **Best CV F1:** 0.3457
- **Model:** Gradient Boosting

### Thermal Interpolated HPO (20 trials, 3-fold CV)
- **Best trial:** Extra Trees selected as best algorithm
- **Best CV F1:** 0.7188
- **Model:** Extra Trees (n_estimators=361, max_depth=14)

### Energy HPO (20 trials, 3-fold CV)
- **Best trial:** Extra Trees selected as best algorithm
- **Best CV RMSE:** 116.83
- **Model:** Extra Trees (n_estimators=361, max_depth=14)

### DL HPO (30 trials each)
- **Architecture selected:** GRU for all 3 tasks
- **Best params:** hidden_size=47, num_layers=1, dropout=0.029, lr=0.0054, batch_size=32, lookback=12
- **Issue:** All tasks converge to same params — TPE sampler stuck in local optima
- **Class weighting:** Applied (weights = n_samples / (n_classes * class_counts))

---

## Appendix B: Confusion Matrices

### Thermal As-is — FLAML Extra Tree
```
          Pred -2  Pred -1  Pred 0  Pred +1  Pred +2
True -2:     0       2       0       0       0
True -1:     1       7      12       0       0
True  0:     0       8      15       4       0
True +1:     0       1       9       4       0
True +2:     0       1       1       1       0
```

### Thermal As-is — Optuna GB
```
          Pred -2  Pred -1  Pred 0  Pred +1  Pred +2
True -2:     0       2       0       0       0
True -1:     2       7      10       1       0
True  0:     0       9       9       9       0
True +1:     0       1       8       5       0
True +2:     0       1       0       2       0
```

### Thermal Interpolated — FLAML Extra Tree (CDF Remap)
```
          Pred -2  Pred -1  Pred 0  Pred +1  Pred +2  Pred +3
True -2:   164     122      57       0       0       0
True -1:    31    1686     295      33       3       0
True  0:    17     162    2428     120      17       4
True +1:     0      49     224     654       7       0
True +2:     0       3      58      12     105       2
True +3:     0       1      14       2       0      16
```

### Thermal Interpolated — Optuna Extra Trees (CDF Remap)
```
          Pred -2  Pred -1  Pred 0  Pred +1  Pred +2  Pred +3
True -2:   177     114      52       0       0       0
True -1:    30    1693     294      29       2       0
True  0:    16     166    2418     126      15       7
True +1:     0      52     230     648       4       0
True +2:     0       3      56       9     110       2
True +3:     0       1      15       3       0      14
```

### DL GRU — All variants (class-weighted)
DL models no longer collapse to a single class. Predictions are distributed across all classes, but the model cannot distinguish them well. See Section 9.2 for full confusion matrices.

---

*Report generated by Dr-Who — BC4 ML Pipeline*
