"""Exploratory data analysis for BC4 data.

Performs descriptive statistics, distribution analysis, correlation analysis,
time-series analysis, statistical group comparisons, and missing data analysis.
Saves all outputs to results/eda/ and results/figures/.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import json
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import pingouin as pg
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from config import EDA_DIR, FIGURES_DIR, RANDOM_STATE
from data_loader import (
    load_sensor, load_consumo, load_votes, load_merged_ml,
    load_df_features, load_features_interp,
)

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", palette="Set2")
FIG_DPI = 300


def _save_fig(fig, name):
    """Save figure as PNG + SVG."""
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure saved -> {name}.png/.svg")


# -- 5a. Descriptive statistics -----------------------------------------------

def descriptive_statistics():
    """Compute and save descriptive statistics for all datasets."""
    print("\n=== 5a. Descriptive Statistics ===")
    results = {}

    for name, loader in [
        ("sensor", load_sensor),
        ("consumo", load_consumo),
        ("votes", load_votes),
        ("merged_ml", load_merged_ml),
        ("df_features", load_df_features),
    ]:
        df = loader()
        stats_dict = {
            "n_rows": len(df),
            "n_cols": len(df.columns),
            "columns": {c: str(df[c].dtype) for c in df.columns},
            "missing_pct": {
                c: round(df[c].isna().mean() * 100, 2)
                for c in df.columns if df[c].isna().any()
            },
        }
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            stats_dict["numeric_summary"] = {
                col: {k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in df[col].describe().to_dict().items()}
                for col in numeric_cols
            }
        results[name] = stats_dict
        print(f"  {name}: {len(df)} rows, {len(df.columns)} cols")

    # Per apartment+room summary for sensor data
    sensor = load_sensor()
    for var in ["temp_c", "rh_pct"]:
        if var in sensor.columns:
            summary = sensor.groupby(["apartment", "room"])[var].agg(
                ["count", "mean", "std", "median", "min", "max"]
            ).round(2).reset_index()
            results[f"sensor_{var}_by_apt_room"] = summary.to_dict(orient="list")

    # Per apartment for energy
    consumo = load_consumo()
    if "energy_wh" in consumo.columns:
        summary = consumo.groupby("apartment")["energy_wh"].agg(
            ["count", "mean", "std", "median", "min", "max"]
        ).round(2).reset_index()
        results["energy_by_apt"] = summary.to_dict(orient="list")

    path = EDA_DIR / "descriptive_stats.json"
    path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"  Saved -> {path.name}")
    return results


# -- 5b. Distribution analysis ------------------------------------------------

def distribution_analysis():
    """Generate distribution figures and normality tests."""
    print("\n=== 5b. Distribution Analysis ===")
    votes = load_votes()
    consumo = load_consumo()
    sensor = load_sensor()

    # Thermal vote distribution
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    votes["thermal"].value_counts().sort_index().plot.bar(ax=axes[0], color="steelblue")
    axes[0].set_title("Thermal Vote Distribution (Overall)")
    axes[0].set_xlabel("Thermal Vote")
    axes[0].set_ylabel("Count")

    votes.groupby("apartment")["thermal"].value_counts().unstack().plot.bar(
        ax=axes[1], stacked=True
    )
    axes[1].set_title("Thermal Votes by Apartment")
    axes[1].set_xlabel("Apartment")

    votes.groupby("room")["thermal"].value_counts().unstack().plot.bar(
        ax=axes[2], stacked=True
    )
    axes[2].set_title("Thermal Votes by Room")
    axes[2].set_xlabel("Room")
    plt.tight_layout()
    _save_fig(fig, "eda_thermal_distribution")

    # Energy distribution
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, apt in enumerate(sorted(consumo["apartment"].unique())):
        data = consumo[consumo["apartment"] == apt]["energy_wh"].dropna()
        axes[i].hist(data, bins=50, color="darkorange", edgecolor="white", alpha=0.8)
        axes[i].set_title(f"Energy Distribution -- {apt}")
        axes[i].set_xlabel("Energy (Wh)")
        axes[i].set_ylabel("Count")
    plt.tight_layout()
    _save_fig(fig, "eda_energy_distribution")

    # Sensor variable distributions
    sensor_vars = ["temp_c", "rh_pct", "co2_ppm", "noise_db", "illuminance_lux", "pm25_ugm3"]
    available = [v for v in sensor_vars if v in sensor.columns]
    n = len(available)
    if n > 0:
        cols = 3
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(15, 4 * rows))
        axes = axes.flatten() if rows > 1 else [axes] if n == 1 else axes
        for i, var in enumerate(available):
            data = sensor[var].dropna()
            if len(data) > 0:
                axes[i].hist(data, bins=50, color="teal", edgecolor="white", alpha=0.8)
                axes[i].set_title(f"{var} Distribution")
                axes[i].set_xlabel(var)
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout()
        _save_fig(fig, "eda_sensor_distributions")

    # Normality tests
    normality = {}
    for var in available:
        data = sensor[var].dropna().sample(min(5000, len(sensor[var].dropna())),
                                           random_state=RANDOM_STATE)
        if len(data) > 3:
            stat, p = stats.shapiro(data)
            normality[var] = {"W_statistic": round(float(stat), 4), "p_value": round(float(p), 6),
                              "normal": bool(p > 0.05)}

    path = EDA_DIR / "normality_tests.json"
    path.write_text(json.dumps(normality, indent=2, default=str), encoding="utf-8")
    print(f"  Normality tests saved -> {path.name}")


# -- 5c. Correlation analysis -------------------------------------------------

def correlation_analysis():
    """Compute and plot correlation matrices."""
    print("\n=== 5c. Correlation Analysis ===")
    datasets = {
        "features_asis": load_df_features(),
        "features_interp": load_features_interp() if load_features_interp.__module__ else None,
        "energy": load_consumo(),
    }

    for name, df in datasets.items():
        if df is None or df.empty:
            continue
        numeric = df.select_dtypes(include=[np.number])
        if len(numeric.columns) < 2:
            continue

        # Pearson
        pearson = numeric.corr(method="pearson").round(3)
        # Spearman
        spearman = numeric.corr(method="spearman").round(3)

        # Save heatmaps
        for method, corr in [("pearson", pearson), ("spearman", spearman)]:
            fig, ax = plt.subplots(figsize=(10, 8))
            mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
            sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                        center=0, vmin=-1, vmax=1, ax=ax, square=True,
                        linewidths=0.5)
            ax.set_title(f"{method.title()} Correlation -- {name}")
            plt.tight_layout()
            _save_fig(fig, f"eda_correlation_{method}_{name}")

        # Strong correlations
        strong = []
        for i in range(len(pearson.columns)):
            for j in range(i + 1, len(pearson.columns)):
                r = pearson.iloc[i, j]
                if abs(r) > 0.5:
                    strong.append({"var1": pearson.columns[i],
                                   "var2": pearson.columns[j],
                                   "pearson_r": round(r, 3)})
        if strong:
            path = EDA_DIR / f"strong_correlations_{name}.json"
            path.write_text(json.dumps(strong, indent=2), encoding="utf-8")
            print(f"  Strong correlations ({name}): {len(strong)} pairs")


# -- 5d. Time-series analysis -------------------------------------------------

def timeseries_analysis():
    """Generate time-series plots, seasonal decomposition, ACF/PACF."""
    print("\n=== 5d. Time-series Analysis ===")
    sensor = load_sensor()
    consumo = load_consumo()

    # Temperature time series per apartment+room
    indoor = sensor[sensor["room"] != "Exterior"].copy()
    combos = indoor.groupby(["apartment", "room"]).size().reset_index()[["apartment", "room"]]
    n = len(combos)
    if n > 0:
        cols = 3
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(18, 4 * rows), sharex=False)
        axes = axes.flatten() if rows > 1 else [axes] if n == 1 else axes
        for i, (_, row) in enumerate(combos.iterrows()):
            data = indoor[(indoor["apartment"] == row["apartment"]) &
                          (indoor["room"] == row["room"])]
            data = data.sort_values("timestamp")
            axes[i].plot(data["timestamp"], data["temp_c"], linewidth=0.5, alpha=0.7)
            axes[i].set_title(f"{row['apartment']} -- {row['room']}")
            axes[i].set_ylabel("Temp ( degC)")
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout()
        _save_fig(fig, "eda_timeseries_temp")

    # Energy daily/weekly patterns
    consumo["hour"] = consumo["timestamp"].dt.hour
    consumo["day_of_week"] = consumo["timestamp"].dt.dayofweek

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    consumo.boxplot(column="energy_wh", by="hour", ax=axes[0])
    axes[0].set_title("Energy by Hour of Day")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("Energy (Wh)")
    consumo.boxplot(column="energy_wh", by="day_of_week", ax=axes[1])
    axes[1].set_title("Energy by Day of Week")
    axes[1].set_xlabel("Day of Week (0=Mon)")
    plt.suptitle("")
    plt.tight_layout()
    _save_fig(fig, "eda_timeseries_energy")

    # Seasonal decomposition for one apartment
    for apt in consumo["apartment"].unique():
        data = consumo[consumo["apartment"] == apt].copy()
        data = data.sort_values("timestamp").set_index("timestamp")
        data = data["energy_wh"].dropna()
        if len(data) > 48:
            try:
                decomp = seasonal_decompose(data, period=24, model="additive")
                fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
                decomp.observed.plot(ax=axes[0], title=f"Observed -- {apt}")
                decomp.trend.plot(ax=axes[1], title="Trend")
                decomp.seasonal.plot(ax=axes[2], title="Seasonal (24h)")
                decomp.resid.plot(ax=axes[3], title="Residual")
                plt.tight_layout()
                _save_fig(fig, f"eda_seasonal_decomposition_{apt}")
            except Exception as e:
                print(f"  Seasonal decomposition failed for {apt}: {e}")

    # ACF/PACF for energy
    data = consumo.sort_values("timestamp").set_index("timestamp")
    data = data[data["apartment"] == data["apartment"].iloc[0]]["energy_wh"].dropna()
    if len(data) > 50:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        plot_acf(data, lags=48, ax=axes[0])
        plot_pacf(data, lags=48, ax=axes[1])
        plt.tight_layout()
        _save_fig(fig, "eda_acf_pacf")


# -- 5e. Group comparisons (statistical tests) --------------------------------

def statistical_tests():
    """Run Kruskal-Wallis, Mann-Whitney, and paired comparisons."""
    print("\n=== 5e. Statistical Tests ===")
    votes = load_votes()
    consumo = load_consumo()
    sensor = load_sensor()
    results = {}

    # Thermal votes by apartment (Kruskal-Wallis)
    groups = [votes[votes["apartment"] == a]["thermal"].dropna().values
              for a in votes["apartment"].unique()]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) >= 2:
        stat, p = stats.kruskal(*groups)
        results["thermal_by_apartment"] = {
            "test": "Kruskal-Wallis", "H_statistic": round(stat, 4),
            "p_value": round(p, 6), "significant": p < 0.05,
        }

    # Thermal votes by room (Kruskal-Wallis)
    groups = [votes[votes["room"] == r]["thermal"].dropna().values
              for r in votes["room"].unique()]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) >= 2:
        stat, p = stats.kruskal(*groups)
        results["thermal_by_room"] = {
            "test": "Kruskal-Wallis", "H_statistic": round(stat, 4),
            "p_value": round(p, 6), "significant": p < 0.05,
        }

    # Energy by tariff period (Kruskal-Wallis)
    for tariff in ["Valle", "Llano", "Punta"]:
        if tariff not in consumo["tariff_period"].values:
            continue
    groups = [consumo[consumo["tariff_period"] == t]["energy_wh"].dropna().values
              for t in ["Valle", "Llano", "Punta"]
              if t in consumo["tariff_period"].values]
    groups = [g for g in groups if len(g) > 0]
    if len(groups) >= 2:
        stat, p = stats.kruskal(*groups)
        results["energy_by_tariff"] = {
            "test": "Kruskal-Wallis", "H_statistic": round(stat, 4),
            "p_value": round(p, 6), "significant": p < 0.05,
        }

    # Indoor vs outdoor temp (paired)
    indoor = sensor[sensor["room"] != "Exterior"][["timestamp", "apartment", "temp_c"]].copy()
    outdoor = sensor[sensor["room"] == "Exterior"][["timestamp", "apartment", "temp_c"]].copy()
    indoor["timestamp"] = indoor["timestamp"].dt.floor("h")
    outdoor["timestamp"] = outdoor["timestamp"].dt.floor("h")
    indoor_avg = indoor.groupby(["timestamp", "apartment"])["temp_c"].mean().reset_index()
    outdoor_avg = outdoor.groupby(["timestamp", "apartment"])["temp_c"].mean().reset_index()
    merged = indoor_avg.merge(outdoor_avg, on=["timestamp", "apartment"],
                              suffixes=("_indoor", "_outdoor"))
    for apt in merged["apartment"].unique():
        data = merged[merged["apartment"] == apt]
        if len(data) > 10:
            stat, p = stats.wilcoxon(data["temp_c_indoor"], data["temp_c_outdoor"])
            results[f"indoor_vs_outdoor_{apt}"] = {
                "test": "Wilcoxon signed-rank", "W_statistic": round(stat, 4),
                "p_value": round(p, 6), "significant": p < 0.05,
                "n": len(data),
            }

    path = EDA_DIR / "statistical_tests.json"
    path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"  Saved -> {path.name}")
    return results


# -- 5f. Missing data analysis ------------------------------------------------

def missing_data_analysis():
    """Analyze and visualize missing data patterns."""
    print("\n=== 5f. Missing Data Analysis ===")
    sensor = load_sensor()
    results = {}

    for name, df in [("sensor", sensor), ("consumo", load_consumo()),
                     ("votes", load_votes())]:
        missing = df.isna().mean() * 100
        missing = missing[missing > 0].round(2)
        if len(missing) > 0:
            results[name] = missing.to_dict()
            print(f"  {name}: {len(missing)} columns with missing data")

    # Missingness heatmap for sensor data
    pivot = sensor.groupby(["apartment", "room"]).apply(
        lambda x: x.isna().mean() * 100
    ).round(1)
    numeric_cols = sensor.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        fig, ax = plt.subplots(figsize=(12, 6))
        pivot_numeric = pivot[numeric_cols] if not pivot.empty else pd.DataFrame()
        if not pivot_numeric.empty:
            sns.heatmap(pivot_numeric, annot=True, fmt=".1f", cmap="YlOrRd",
                        ax=ax, linewidths=0.5)
            ax.set_title("Missing Data Percentage by Apartment+Room (Sensor)")
            plt.tight_layout()
            _save_fig(fig, "eda_missingness")

    path = EDA_DIR / "missing_data.json"
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"  Saved -> {path.name}")


# -- 5g. EDA summary report ---------------------------------------------------

def generate_eda_report():
    """Auto-generate a markdown summary of EDA findings."""
    print("\n=== 5g. EDA Summary Report ===")
    report = ["# BC4 EDA Summary Report\n"]
    report.append(f"Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")

    # Load saved results
    desc_path = EDA_DIR / "descriptive_stats.json"
    stats_path = EDA_DIR / "statistical_tests.json"
    missing_path = EDA_DIR / "missing_data.json"

    if desc_path.exists():
        desc = json.loads(desc_path.read_text(encoding="utf-8"))
        report.append("## Dataset Overview\n")
        for name, info in desc.items():
            if isinstance(info, dict) and "n_rows" in info:
                report.append(f"- **{name}**: {info['n_rows']} rows, {info['n_cols']} columns")

    if stats_path.exists():
        tests = json.loads(stats_path.read_text(encoding="utf-8"))
        report.append("\n## Statistical Tests\n")
        for name, result in tests.items():
            sig = "OK significant" if result.get("significant") else "NO not significant"
            report.append(f"- **{name}**: p={result.get('p_value', 'N/A')} ({sig})")

    if missing_path.exists():
        missing = json.loads(missing_path.read_text(encoding="utf-8"))
        report.append("\n## Missing Data\n")
        for name, cols in missing.items():
            report.append(f"- **{name}**: {len(cols)} columns with missing values")

    report.append("\n## Figures\n")
    report.append("All figures saved to `results/figures/eda_*.png`")

    report_text = "\n".join(report)
    path = EDA_DIR / "eda_report.md"
    path.write_text(report_text, encoding="utf-8")
    print(f"  Saved -> {path.name}")


# -- Main ---------------------------------------------------------------------

def run_eda():
    """Run complete EDA pipeline."""
    print("=" * 60)
    print("BC4 Exploratory Data Analysis")
    print("=" * 60)

    descriptive_statistics()
    distribution_analysis()
    correlation_analysis()
    timeseries_analysis()
    statistical_tests()
    missing_data_analysis()
    generate_eda_report()

    print("\n" + "=" * 60)
    print("EDA complete! Results in results/eda/ and results/figures/")
    print("=" * 60)


if __name__ == "__main__":
    run_eda()
