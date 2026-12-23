"""Statistical analysis of interpolation methods for ordinal thermal vote data.

Compares:
1. As-is (original) thermal vote distribution
2. Current linear interpolation (rounded)
3. Alternative methods: nearest-neighbor, forward-fill, spline, ordinal-median
4. CDF-based remapping (preserves original class proportions)
5. Markov chain transition matrix (preserves temporal dynamics)

Statistical tests:
- Chi-square goodness of fit (interpolated vs as-is proportions)
- Mann-Whitney U (rank distribution comparison)
- Kolmogorov-Smirnov (CDF comparison)
- Jensen-Shannon divergence (distribution similarity)
- Wasserstein distance (earth mover's distance)
- Effect size (Cohen's d / Cliff's delta)

Generates comparison figures and saves results as JSON.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance, mannwhitneyu, ks_2samp, chisquare

from config import (
    SENSOR_FILE, VOTES_FILE, FIGURES_DIR, EDA_DIR,
    THERMAL_RANGE,
)
from data_loader import load_sensor, load_votes


# -- Helper functions ----------------------------------------------------------

def get_distribution(values, vote_range=(-2, 3)):
    """Return probability distribution over vote categories."""
    counts = pd.Series(values).value_counts().reindex(
        range(vote_range[0], vote_range[1] + 1), fill_value=0
    )
    probs = counts / counts.sum()
    return counts.values, probs.values


def cohens_d(a, b):
    """Cohen's d effect size."""
    pooled_std = np.sqrt((np.std(a, ddof=1) ** 2 + np.std(b, ddof=1) ** 2) / 2)
    if pooled_std == 0:
        return 0.0
    return (np.mean(a) - np.mean(b)) / pooled_std


def cliffs_delta(a, b):
    """Cliff's delta for ordinal data."""
    a = np.asarray(a)
    b = np.asarray(b)
    n = len(a) * len(b)
    if n == 0:
        return 0.0
    more = sum(1 for x in a for y in b if x > y)
    less = sum(1 for x in a for y in b if x < y)
    return (more - less) / n


def interpret_cliffs_delta(d):
    """Interpret Cliff's delta magnitude."""
    ad = abs(d)
    if ad < 0.147:
        return "negligible"
    elif ad < 0.33:
        return "small"
    elif ad < 0.474:
        return "medium"
    else:
        return "large"


def run_distribution_tests(as_is_values, interp_values, label=""):
    """Run all statistical tests comparing two distributions."""
    as_is_counts, as_is_probs = get_distribution(as_is_values)
    interp_counts, interp_probs = get_distribution(interp_values)

    # Chi-square goodness of fit (interp observed vs as-is expected proportions)
    expected = as_is_probs * interp_counts.sum()
    expected = np.where(expected == 0, 1e-10, expected)
    chi2_stat, chi2_p = chisquare(interp_counts, f_exp=expected)

    # Mann-Whitney U
    mw_stat, mw_p = mannwhitneyu(as_is_values, interp_values, alternative="two-sided")

    # Kolmogorov-Smirnov
    ks_stat, ks_p = ks_2samp(as_is_values, interp_values)

    # Jensen-Shannon divergence
    js_div = jensenshannon(as_is_probs, interp_probs)

    # Wasserstein distance
    w_dist = wasserstein_distance(as_is_values, interp_values)

    # Effect sizes
    cd = cohens_d(as_is_values, interp_values)
    clift = cliffs_delta(as_is_values, interp_values)

    return {
        "label": label,
        "n_as_is": len(as_is_values),
        "n_interp": len(interp_values),
        "chi_square": {
            "statistic": round(chi2_stat, 4),
            "p_value": round(chi2_p, 6),
            "significant": bool(chi2_p < 0.05),
            "interpretation": "distributions differ significantly" if chi2_p < 0.05 else "no significant difference",
        },
        "mann_whitney_u": {
            "statistic": round(mw_stat, 4),
            "p_value": round(mw_p, 6),
            "significant": bool(mw_p < 0.05),
            "interpretation": "rank distributions differ" if mw_p < 0.05 else "rank distributions similar",
        },
        "kolmogorov_smirnov": {
            "statistic": round(ks_stat, 4),
            "p_value": round(ks_p, 6),
            "significant": bool(ks_p < 0.05),
            "interpretation": "CDFs differ significantly" if ks_p < 0.05 else "CDFs similar",
        },
        "jensen_shannon_divergence": round(float(js_div), 6),
        "wasserstein_distance": round(float(w_dist), 6),
        "cohens_d": round(float(cd), 4),
        "cliffs_delta": {
            "value": round(float(clift), 4),
            "magnitude": interpret_cliffs_delta(clift),
        },
        "as_is_mean": round(float(np.mean(as_is_values)), 4),
        "interp_mean": round(float(np.mean(interp_values)), 4),
        "as_is_std": round(float(np.std(as_is_values, ddof=1)), 4),
        "interp_std": round(float(np.std(interp_values, ddof=1)), 4),
        "as_is_median": float(np.median(as_is_values)),
        "interp_median": float(np.median(interp_values)),
        "as_is_proportions": {int(k): round(float(v), 6) for k, v in zip(range(-2, 4), as_is_probs)},
        "interp_proportions": {int(k): round(float(v), 6) for k, v in zip(range(-2, 4), interp_probs)},
    }


# -- Alternative interpolation methods -----------------------------------------

def interp_linear_rounded(sensor_ts, vote_ts, vote_thermal, vote_range):
    """Current method: linear interpolation + round + clip."""
    values = np.interp(sensor_ts, vote_ts, vote_thermal)
    values = np.round(values).astype(int)
    values = np.clip(values, vote_range[0], vote_range[1])
    return values


def interp_nearest_neighbor(sensor_ts, vote_ts, vote_thermal, vote_range):
    """Nearest-neighbor: assign closest vote value (no averaging)."""
    values = np.zeros(len(sensor_ts))
    for i, t in enumerate(sensor_ts):
        idx = np.argmin(np.abs(vote_ts - t))
        values[i] = vote_thermal[idx]
    values = np.clip(values.astype(int), vote_range[0], vote_range[1])
    return values


def interp_forward_fill(sensor_ts, vote_ts, vote_thermal, vote_range):
    """Forward-fill: carry forward last known vote until next vote arrives."""
    values = np.full(len(sensor_ts), np.nan)
    for i, t in enumerate(sensor_ts):
        past_mask = vote_ts <= t
        if past_mask.any():
            values[i] = vote_thermal[past_mask][-1]
        else:
            values[i] = vote_thermal[0]
    values = np.clip(values.astype(int), vote_range[0], vote_range[1])
    return values


def interp_spline(sensor_ts, vote_ts, vote_thermal, vote_range):
    """Cubic spline interpolation + round + clip."""
    from scipy.interpolate import CubicSpline
    if len(vote_ts) < 4:
        return interp_linear_rounded(sensor_ts, vote_ts, vote_thermal, vote_range)
    try:
        cs = CubicSpline(vote_ts, vote_thermal, extrapolate=False)
        values = cs(sensor_ts)
        values = np.nan_to_num(values, nan=np.median(vote_thermal))
        values = np.round(values).astype(int)
        values = np.clip(values, -2, 3)
        return values
    except Exception:
        return interp_linear_rounded(sensor_ts, vote_ts, vote_thermal, vote_range)


def interp_ordinal_median(sensor_ts, vote_ts, vote_thermal, vote_range, window_hours=6):
    """Sliding-window median: use median of votes within +/-window_hours."""
    values = np.zeros(len(sensor_ts))
    window_sec = window_hours * 3600
    for i, t in enumerate(sensor_ts):
        mask = np.abs(vote_ts - t) <= window_sec
        if mask.any():
            values[i] = np.median(vote_thermal[mask])
        else:
            idx = np.argmin(np.abs(vote_ts - t))
            values[i] = vote_thermal[idx]
    values = np.clip(values.astype(int), vote_range[0], vote_range[1])
    return values


def run_all_interpolations(sensor_df, votes_df, vote_range):
    """Run all 5 interpolation methods and return a dict of results."""
    methods = {
        "linear_rounded": interp_linear_rounded,
        "nearest_neighbor": interp_nearest_neighbor,
        "forward_fill": interp_forward_fill,
        "cubic_spline": interp_spline,
        "ordinal_median_6h": interp_ordinal_median,
    }

    results = {}
    for method_name, method_fn in methods.items():
        print(f"  Running {method_name}...")
        df = sensor_df.copy()
        df["thermal_interp"] = np.nan

        vote_combos = votes_df[["apartment", "room"]].drop_duplicates().values
        for apt, room in vote_combos:
            sensor_mask = (df["apartment"] == apt) & (df["room"] == room)
            sensor_subset = df[sensor_mask].copy()
            if sensor_subset.empty:
                continue

            vote_mask = (votes_df["apartment"] == apt) & (votes_df["room"] == room)
            vote_subset = votes_df[vote_mask].sort_values("created_at")
            if vote_subset.empty:
                continue

            sensor_ts = sensor_subset["timestamp"].astype(np.int64).values / 1e9
            vote_ts = vote_subset["created_at"].astype(np.int64).values / 1e9
            vote_thermal = vote_subset["thermal"].astype(float).values

            values = method_fn(sensor_ts, vote_ts, vote_thermal, vote_range)
            df.loc[sensor_mask, "thermal_interp"] = values

        # Build features (same aggregation as original)
        indoor_rooms = ["Bedroom", "Office", "Living Room", "Kitchen"]
        df_indoor = df[df["room"].isin(indoor_rooms)]
        df_indoor = df_indoor.dropna(subset=["thermal_interp", "temp_c"])
        df_indoor = df_indoor.copy()
        df_indoor["timestamp_hour"] = df_indoor["timestamp"].dt.floor("h")
        hourly = df_indoor.groupby(["timestamp_hour", "apartment", "room"]).agg(
            thermal_interp=("thermal_interp", "first"),
        ).reset_index()

        thermal_values = hourly["thermal_interp"].astype(int).values
        results[method_name] = thermal_values
        dist = pd.Series(thermal_values).value_counts().sort_index().to_dict()
        print(f"    Distribution: {dist}")

    return results


# -- CDF-based remapping interpolation -----------------------------------------

def run_cdf_remap_interpolation(sensor_df, votes_df, as_is_values, vote_range):
    """CDF-based remapping: linear interp -> percentile rank -> map to original CDF.

    Steps:
    1. Calculate original CDF thresholds from as-is vote proportions
    2. Run linear interpolation (continuous, NO rounding)
    3. Compute percentile ranks of all continuous values
    4. Map percentiles to ordinal classes based on original CDF thresholds

    This forces the interpolated distribution to match the original proportions.
    """
    classes = list(range(vote_range[0], vote_range[1] + 1))

    # Step 1: Calculate original CDF thresholds
    counts = pd.Series(as_is_values).value_counts().reindex(classes, fill_value=0)
    props = counts / counts.sum()
    cumprops = props.cumsum()

    thresholds = []
    prev = 0.0
    for cls in classes:
        high = float(cumprops[cls])
        thresholds.append((prev, high))
        prev = high

    print(f"  CDF thresholds: {dict(zip(classes, thresholds))}")

    # Step 2: Linear interpolation (continuous, no rounding) for all combos
    df = sensor_df.copy()
    df["thermal_continuous"] = np.nan

    vote_combos = votes_df[["apartment", "room"]].drop_duplicates().values
    for apt, room in vote_combos:
        sensor_mask = (df["apartment"] == apt) & (df["room"] == room)
        sensor_subset = df[sensor_mask].copy()
        if sensor_subset.empty:
            continue

        vote_mask = (votes_df["apartment"] == apt) & (votes_df["room"] == room)
        vote_subset = votes_df[vote_mask].sort_values("created_at")
        if vote_subset.empty:
            continue

        sensor_ts = sensor_subset["timestamp"].astype(np.int64).values / 1e9
        vote_ts = vote_subset["created_at"].astype(np.int64).values / 1e9
        vote_thermal = vote_subset["thermal"].astype(float).values

        interp_values = np.interp(sensor_ts, vote_ts, vote_thermal)
        df.loc[sensor_mask, "thermal_continuous"] = interp_values

    # Step 3: Build features (hourly aggregation)
    indoor_rooms = ["Bedroom", "Office", "Living Room", "Kitchen"]
    df_indoor = df[df["room"].isin(indoor_rooms)]
    df_indoor = df_indoor.dropna(subset=["thermal_continuous", "temp_c"])
    df_indoor = df_indoor.copy()
    df_indoor["timestamp_hour"] = df_indoor["timestamp"].dt.floor("h")
    hourly = df_indoor.groupby(["timestamp_hour", "apartment", "room"]).agg(
        thermal_continuous=("thermal_continuous", "first"),
    ).reset_index()

    # Step 4: Compute percentile ranks globally
    continuous_values = hourly["thermal_continuous"].values
    percentile_ranks = pd.Series(continuous_values).rank(pct=True).values

    # Step 5: Map percentiles to classes based on original CDF thresholds
    result = np.zeros(len(percentile_ranks), dtype=int)
    for i, r in enumerate(percentile_ranks):
        assigned = False
        for j, (low, high) in enumerate(thresholds):
            if low <= r < high:
                result[i] = classes[j]
                assigned = True
                break
        if not assigned:
            result[i] = classes[-1]

    return result


# -- Markov chain transition matrix interpolation ------------------------------

def _get_period(hour):
    """Classify hour into morning/afternoon/evening."""
    if 6 <= hour < 12:
        return "morning"
    elif 12 <= hour < 18:
        return "afternoon"
    else:
        return "evening"


def _matrix_power_t(P, t):
    """Compute P^t (fractional matrix power) via eigendecomposition.

    For a transition matrix P, P^t gives the transition probabilities
    for a fraction t of the full time interval.
    """
    n = P.shape[0]
    try:
        eigenvalues, eigenvectors = np.linalg.eig(P)
        if np.any(np.iscomplex(eigenvalues)):
            eigenvalues = np.real(eigenvalues)
            eigenvectors = np.real(eigenvectors)
        eigenvalues = np.maximum(eigenvalues, 0)
        D_t = np.diag(eigenvalues ** t)
        V_inv = np.linalg.inv(eigenvectors)
        P_t = eigenvectors @ D_t @ V_inv
        P_t = np.real(P_t)
        P_t = np.maximum(P_t, 0)
        row_sums = P_t.sum(axis=1, keepdims=True)
        P_t = np.where(row_sums > 0, P_t / row_sums, 1.0 / n)
        return P_t
    except Exception:
        return (1 - t) * np.eye(n) + t * P


def run_markov_interpolation(sensor_df, votes_df, vote_range, random_state=42):
    """Markov chain interpolation using transition matrices.

    Steps:
    1. Build transition matrices from original votes (period-to-period)
    2. For each sensor timestamp between two votes:
       a. Determine the transition period pair (e.g., morning->afternoon)
       b. Compute time fraction t between the two votes
       c. Compute P^t (fractional matrix power)
       d. Sample from the row corresponding to the current vote's class
    3. This preserves both the marginal distribution and temporal dynamics
    """
    np.random.seed(random_state)

    classes = list(range(vote_range[0], vote_range[1] + 1))
    n_classes = len(classes)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {i: c for i, c in enumerate(classes)}

    # Step 1: Build transition matrices from original votes
    transition_counts = {}

    vote_combos = votes_df[["apartment", "room"]].drop_duplicates().values
    for apt, room in vote_combos:
        vote_mask = (votes_df["apartment"] == apt) & (votes_df["room"] == room)
        subset = votes_df[vote_mask].sort_values("created_at").copy()
        if len(subset) < 2:
            continue

        subset["period"] = subset["created_at"].dt.hour.apply(_get_period)
        thermals = subset["thermal"].values
        periods = subset["period"].values

        for i in range(len(subset) - 1):
            from_p = periods[i]
            to_p = periods[i + 1]
            key = (from_p, to_p)

            if key not in transition_counts:
                transition_counts[key] = np.zeros((n_classes, n_classes))

            from_idx = class_to_idx.get(int(thermals[i]))
            to_idx = class_to_idx.get(int(thermals[i + 1]))
            if from_idx is not None and to_idx is not None:
                transition_counts[key][from_idx, to_idx] += 1

    # Normalize to probability matrices
    transition_matrices = {}
    for key, counts in transition_counts.items():
        row_sums = counts.sum(axis=1, keepdims=True)
        P = np.where(row_sums > 0, counts / row_sums, 1.0 / n_classes)
        transition_matrices[key] = P

    # Build default transition matrix (aggregate of all transitions)
    all_counts = sum(transition_counts.values())
    row_sums = all_counts.sum(axis=1, keepdims=True)
    default_P = np.where(row_sums > 0, all_counts / row_sums, 1.0 / n_classes)

    print(f"  Transition matrices built: {list(transition_matrices.keys())}")
    for key, P in transition_matrices.items():
        print(f"    {key}: {P.shape}, non-zero rows: {(P.sum(axis=1) > 0).sum()}")

    # Step 2: Generate interpolated values for each apartment+room
    df = sensor_df.copy()
    df["thermal_markov"] = np.nan

    for apt, room in vote_combos:
        sensor_mask = (df["apartment"] == apt) & (df["room"] == room)
        sensor_subset = df[sensor_mask].copy()
        if sensor_subset.empty:
            continue

        vote_mask = (votes_df["apartment"] == apt) & (votes_df["room"] == room)
        vote_subset = votes_df[vote_mask].sort_values("created_at").copy()
        if vote_subset.empty:
            continue

        vote_subset["period"] = vote_subset["created_at"].dt.hour.apply(_get_period)

        sensor_ts = sensor_subset["timestamp"].astype(np.int64).values / 1e9
        vote_ts = vote_subset["created_at"].astype(np.int64).values / 1e9
        vote_thermal = vote_subset["thermal"].astype(int).values
        vote_periods = vote_subset["period"].values

        values = np.zeros(len(sensor_ts), dtype=int)

        for i, t in enumerate(sensor_ts):
            if t <= vote_ts[0]:
                values[i] = vote_thermal[0]
                continue
            if t >= vote_ts[-1]:
                values[i] = vote_thermal[-1]
                continue

            idx = np.searchsorted(vote_ts, t) - 1
            from_thermal = int(vote_thermal[idx])
            from_period = vote_periods[idx]
            to_period = vote_periods[idx + 1]

            t_frac = (t - vote_ts[idx]) / (vote_ts[idx + 1] - vote_ts[idx])
            t_frac = float(np.clip(t_frac, 0.0, 1.0))

            key = (from_period, to_period)
            P = transition_matrices.get(key, default_P)

            P_t = _matrix_power_t(P, t_frac)

            from_idx = class_to_idx.get(from_thermal, 0)
            probs = P_t[from_idx, :]
            probs = np.maximum(probs, 0)
            probs = probs / probs.sum()

            values[i] = idx_to_class[np.random.choice(n_classes, p=probs)]

        df.loc[sensor_mask, "thermal_markov"] = values

    # Step 3: Build features (hourly aggregation)
    indoor_rooms = ["Bedroom", "Office", "Living Room", "Kitchen"]
    df_indoor = df[df["room"].isin(indoor_rooms)]
    df_indoor = df_indoor.dropna(subset=["thermal_markov", "temp_c"])
    df_indoor = df_indoor.copy()
    df_indoor["timestamp_hour"] = df_indoor["timestamp"].dt.floor("h")
    hourly = df_indoor.groupby(["timestamp_hour", "apartment", "room"]).agg(
        thermal_markov=("thermal_markov", "first"),
    ).reset_index()

    return hourly["thermal_markov"].astype(int).values


# -- Main analysis -------------------------------------------------------------

def main():
    print("=" * 70)
    print("Interpolation Statistical Analysis")
    print("=" * 70)

    # Load data
    print("\nLoading data...")
    sensor_df = load_sensor()
    votes_df = load_votes()
    as_is_thermal = votes_df["thermal"].values
    print(f"  As-is votes: {len(as_is_thermal)} samples")
    print(f"  As-is distribution: {pd.Series(as_is_thermal).value_counts().sort_index().to_dict()}")

    # Run all interpolation methods
    print("\nRunning interpolation methods...")
    vote_range = (-2, 3)
    all_interp = run_all_interpolations(sensor_df, votes_df, vote_range)

    # Run CDF-based remapping
    print("\n  Running cdf_remap...")
    cdf_values = run_cdf_remap_interpolation(sensor_df, votes_df, as_is_thermal, vote_range)
    all_interp["cdf_remap"] = cdf_values
    dist = pd.Series(cdf_values).value_counts().sort_index().to_dict()
    print(f"    Distribution: {dist}")

    # Run Markov chain interpolation
    print("\n  Running markov_chain...")
    markov_values = run_markov_interpolation(sensor_df, votes_df, vote_range)
    all_interp["markov_chain"] = markov_values
    dist = pd.Series(markov_values).value_counts().sort_index().to_dict()
    print(f"    Distribution: {dist}")

    # Run statistical tests for each method vs as-is
    print("\n" + "=" * 70)
    print("Statistical Comparison: As-is vs Each Interpolation Method")
    print("=" * 70)

    all_results = {}
    for method_name, interp_values in all_interp.items():
        print(f"\n--- {method_name} ---")
        result = run_distribution_tests(as_is_thermal, interp_values, label=method_name)
        all_results[method_name] = result

        print(f"  N: as-is={result['n_as_is']}, interp={result['n_interp']}")
        print(f"  Mean: as-is={result['as_is_mean']}, interp={result['interp_mean']}")
        print(f"  Std:  as-is={result['as_is_std']}, interp={result['interp_std']}")
        print(f"  Chi-square: stat={result['chi_square']['statistic']}, p={result['chi_square']['p_value']}, significant={result['chi_square']['significant']}")
        print(f"  Mann-Whitney: stat={result['mann_whitney_u']['statistic']}, p={result['mann_whitney_u']['p_value']}, significant={result['mann_whitney_u']['significant']}")
        print(f"  KS: stat={result['kolmogorov_smirnov']['statistic']}, p={result['kolmogorov_smirnov']['p_value']}, significant={result['kolmogorov_smirnov']['significant']}")
        print(f"  JS divergence: {result['jensen_shannon_divergence']}")
        print(f"  Wasserstein distance: {result['wasserstein_distance']}")
        print(f"  Cohen's d: {result['cohens_d']}")
        print(f"  Cliff's delta: {result['cliffs_delta']['value']} ({result['cliffs_delta']['magnitude']})")

    # Pairwise comparison between methods
    print("\n" + "=" * 70)
    print("Pairwise Comparison Between Interpolation Methods")
    print("=" * 70)

    method_names = list(all_interp.keys())
    pairwise = {}
    for i, m1 in enumerate(method_names):
        for j, m2 in enumerate(method_names):
            if i >= j:
                continue
            v1 = all_interp[m1]
            v2 = all_interp[m2]
            _, p_mw = mannwhitneyu(v1, v2, alternative="two-sided")
            _, p_ks = ks_2samp(v1, v2)
            _, probs1 = get_distribution(v1)
            _, probs2 = get_distribution(v2)
            js = jensenshannon(probs1, probs2)
            wd = wasserstein_distance(v1, v2)
            key = f"{m1}_vs_{m2}"
            pairwise[key] = {
                "mann_whitney_p": round(float(p_mw), 6),
                "ks_p": round(float(p_ks), 6),
                "js_divergence": round(float(js), 6),
                "wasserstein_distance": round(float(wd), 6),
                "same_distribution": bool(p_mw > 0.05),
            }
            print(f"  {key}: MW p={p_mw:.4f}, KS p={p_ks:.4f}, JS={js:.6f}, WD={wd:.4f}, same={p_mw > 0.05}")

    # Summary table
    print("\n" + "=" * 70)
    print("Summary: Distribution Preservation Ranking")
    print("=" * 70)
    print(f"{'Method':<25} {'JS div':<10} {'Wasser':<10} {'Cliff d':<10} {'Magnitude':<12} {'Same?'}")
    print("-" * 80)

    ranking = sorted(all_results.items(), key=lambda x: x[1]["jensen_shannon_divergence"])
    for method_name, result in ranking:
        same = "Yes" if not result["chi_square"]["significant"] else "No"
        print(f"{method_name:<25} {result['jensen_shannon_divergence']:<10} {result['wasserstein_distance']:<10} {result['cliffs_delta']['value']:<10} {result['cliffs_delta']['magnitude']:<12} {same}")

    # Save results
    output = {
        "as_is_distribution": {int(k): int(v) for k, v in pd.Series(as_is_thermal).value_counts().sort_index().items()},
        "as_is_stats": {
            "n": len(as_is_thermal),
            "mean": round(float(np.mean(as_is_thermal)), 4),
            "std": round(float(np.std(as_is_thermal, ddof=1)), 4),
            "median": float(np.median(as_is_thermal)),
            "min": int(np.min(as_is_thermal)),
            "max": int(np.max(as_is_thermal)),
        },
        "method_comparisons": all_results,
        "pairwise_methods": pairwise,
        "ranking_by_js_divergence": [r[0] for r in ranking],
    }

    output_path = EDA_DIR / "interpolation_analysis.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults saved -> {output_path}")

    # -- Generate figures -------------------------------------------------------
    print("\nGenerating figures...")

    # Figure 1: Distribution comparison (bar chart)
    n_methods = len(all_interp)
    n_cols = 3
    n_rows = int(np.ceil((n_methods + 1) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))
    fig.suptitle("Thermal Vote Distribution: As-is vs Interpolation Methods", fontsize=14, fontweight="bold")

    vote_categories = list(range(-2, 4))
    as_is_counts, as_is_probs = get_distribution(as_is_thermal)

    # Flatten axes for easy indexing
    axes_flat = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else list(axes)

    # As-is plot
    ax = axes_flat[0]
    ax.bar(vote_categories, as_is_probs, color="steelblue", alpha=0.8, edgecolor="black")
    ax.set_title("As-is (Original Votes)", fontweight="bold")
    ax.set_xlabel("Thermal Vote")
    ax.set_ylabel("Proportion")
    ax.set_xticks(vote_categories)
    ax.set_ylim(0, 0.55)

    # Interpolation methods
    for idx, (method_name, _) in enumerate(all_interp.items()):
        ax = axes_flat[idx + 1]
        _, interp_probs = get_distribution(all_interp[method_name])
        x = np.arange(len(vote_categories))
        width = 0.35
        ax.bar(x - width/2, as_is_probs, width, label="As-is", color="steelblue", alpha=0.7, edgecolor="black")
        ax.bar(x + width/2, interp_probs, width, label=method_name, color="coral", alpha=0.7, edgecolor="black")
        ax.set_title(method_name.replace("_", " ").title(), fontweight="bold")
        ax.set_xlabel("Thermal Vote")
        ax.set_ylabel("Proportion")
        ax.set_xticks(x)
        ax.set_xticklabels(vote_categories)
        ax.set_ylim(0, 0.55)
        ax.legend(fontsize=8)

    # Hide unused subplots
    for idx in range(n_methods + 1, len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "interpolation_distribution_comparison"
    plt.savefig(f"{fig_path}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{fig_path}.svg", bbox_inches="tight")
    plt.close()
    print(f"  Figure saved -> {fig_path.name}.png/.svg")

    # Figure 2: Statistical metrics comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Interpolation Method Comparison: Distribution Distance Metrics", fontsize=14, fontweight="bold")

    methods = list(all_results.keys())
    js_values = [all_results[m]["jensen_shannon_divergence"] for m in methods]
    w_values = [all_results[m]["wasserstein_distance"] for m in methods]
    cd_values = [all_results[m]["cohens_d"] for m in methods]
    clift_values = [all_results[m]["cliffs_delta"]["value"] for m in methods]

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336", "#00BCD4", "#795548"]

    ax = axes[0, 0]
    bars = ax.barh(methods, js_values, color=colors, alpha=0.8, edgecolor="black")
    ax.set_xlabel("Jensen-Shannon Divergence (lower = more similar)")
    ax.set_title("JS Divergence vs As-is", fontweight="bold")
    for bar, val in zip(bars, js_values):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, f"{val:.4f}", va="center", fontsize=9)

    ax = axes[0, 1]
    bars = ax.barh(methods, w_values, color=colors, alpha=0.8, edgecolor="black")
    ax.set_xlabel("Wasserstein Distance (lower = more similar)")
    ax.set_title("Wasserstein Distance vs As-is", fontweight="bold")
    for bar, val in zip(bars, w_values):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, f"{val:.4f}", va="center", fontsize=9)

    ax = axes[1, 0]
    bars = ax.barh(methods, cd_values, color=colors, alpha=0.8, edgecolor="black")
    ax.set_xlabel("Cohen's d (closer to 0 = more similar)")
    ax.set_title("Cohen's d vs As-is", fontweight="bold")
    for bar, val in zip(bars, cd_values):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, f"{val:.4f}", va="center", fontsize=9)

    ax = axes[1, 1]
    bars = ax.barh(methods, clift_values, color=colors, alpha=0.8, edgecolor="black")
    ax.set_xlabel("Cliff's delta (closer to 0 = more similar)")
    ax.set_title("Cliff's Delta vs As-is", fontweight="bold")
    for bar, val in zip(bars, clift_values):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, f"{val:.4f}", va="center", fontsize=9)

    plt.tight_layout()
    fig_path2 = FIGURES_DIR / "interpolation_metrics_comparison"
    plt.savefig(f"{fig_path2}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{fig_path2}.svg", bbox_inches="tight")
    plt.close()
    print(f"  Figure saved -> {fig_path2.name}.png/.svg")

    # Figure 3: CDF comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title("Cumulative Distribution Functions: As-is vs Interpolation Methods", fontsize=14, fontweight="bold")

    # As-is CDF
    as_is_sorted = np.sort(as_is_thermal)
    as_is_cdf = np.arange(1, len(as_is_sorted) + 1) / len(as_is_sorted)
    ax.step(as_is_sorted, as_is_cdf, where="post", label="As-is", linewidth=2.5, color="black")

    colors_interp = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336", "#00BCD4", "#795548"]
    for idx, (method_name, interp_values) in enumerate(all_interp.items()):
        interp_sorted = np.sort(interp_values)
        interp_cdf = np.arange(1, len(interp_sorted) + 1) / len(interp_sorted)
        ax.step(interp_sorted, interp_cdf, where="post", label=method_name, linewidth=1.5, alpha=0.8, color=colors_interp[idx])

    ax.set_xlabel("Thermal Vote")
    ax.set_ylabel("Cumulative Probability")
    ax.set_xticks(range(-2, 4))
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_path3 = FIGURES_DIR / "interpolation_cdf_comparison"
    plt.savefig(f"{fig_path3}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{fig_path3}.svg", bbox_inches="tight")
    plt.close()
    print(f"  Figure saved -> {fig_path3.name}.png/.svg")

    # Figure 4: Mean & Std comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Distribution Characteristics: Mean & Std Comparison", fontsize=14, fontweight="bold")

    all_labels = ["As-is"] + methods
    means = [output["as_is_stats"]["mean"]] + [all_results[m]["interp_mean"] for m in methods]
    stds = [output["as_is_stats"]["std"]] + [all_results[m]["interp_std"] for m in methods]
    bar_colors = ["#333333"] + colors_interp

    ax = axes[0]
    bars = ax.bar(all_labels, means, color=bar_colors, alpha=0.8, edgecolor="black")
    ax.set_ylabel("Mean Vote")
    ax.set_title("Mean Thermal Vote", fontweight="bold")
    ax.axhline(y=output["as_is_stats"]["mean"], color="gray", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f"{val:.3f}", ha="center", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    ax = axes[1]
    bars = ax.bar(all_labels, stds, color=bar_colors, alpha=0.8, edgecolor="black")
    ax.set_ylabel("Std Dev")
    ax.set_title("Standard Deviation of Thermal Vote", fontweight="bold")
    ax.axhline(y=output["as_is_stats"]["std"], color="gray", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f"{val:.3f}", ha="center", fontsize=9)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")

    plt.tight_layout()
    fig_path4 = FIGURES_DIR / "interpolation_mean_std_comparison"
    plt.savefig(f"{fig_path4}.png", dpi=300, bbox_inches="tight")
    plt.savefig(f"{fig_path4}.svg", bbox_inches="tight")
    plt.close()
    print(f"  Figure saved -> {fig_path4.name}.png/.svg")

    print("\n" + "=" * 70)
    print("Analysis complete!")
    print("=" * 70)
    return output


if __name__ == "__main__":
    main()
