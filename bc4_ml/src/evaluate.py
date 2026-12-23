"""Evaluation and comparison of all trained models.

Loads metrics from results/metrics/, builds comparison tables,
and runs statistical comparisons between models.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

from config import METRICS_DIR


def load_all_metrics() -> list[dict]:
    """Load all metric JSON files from results/metrics/."""
    metrics = []
    for f in sorted(METRICS_DIR.glob("*.json")):
        if f.name in ("all_models_summary.csv", "statistical_comparison.json"):
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        metrics.append(data)
    return metrics


def build_comparison_tables():
    """Build and save comparison tables for all targets."""
    print("\n=== Building comparison tables ===")
    all_metrics = load_all_metrics()
    if not all_metrics:
        print("  No metrics found. Run ML pipelines first.")
        return

    rows = []
    for m in all_metrics:
        row = {
            "target": m.get("target"),
            "approach": m.get("approach"),
            "model": m.get("model_name"),
        }
        metrics = m.get("metrics", {})
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)

    # Save overall summary
    summary_path = METRICS_DIR / "all_models_summary.csv"
    df.to_csv(summary_path, index=False)
    print(f"  Overall summary -> {summary_path.name} ({len(df)} models)")

    # Thermal comparison
    thermal = df[df["target"] == "thermal"]
    if not thermal.empty:
        path = METRICS_DIR / "thermal_comparison_table.csv"
        thermal.to_csv(path, index=False)
        print(f"  Thermal comparison -> {path.name} ({len(thermal)} models)")

    # Energy comparison
    energy = df[df["target"] == "energy"]
    if not energy.empty:
        path = METRICS_DIR / "energy_comparison_table.csv"
        energy.to_csv(path, index=False)
        print(f"  Energy comparison -> {path.name} ({len(energy)} models)")

    return df


def statistical_model_comparison():
    """Run statistical tests comparing model performance."""
    print("\n=== Statistical model comparison ===")
    all_metrics = load_all_metrics()
    if len(all_metrics) < 2:
        print("  Not enough models for comparison.")
        return

    # Compare as-is vs interpolated for thermal classification
    thermal_asis = [m for m in all_metrics
                    if m.get("target") == "thermal" and m.get("approach") == "asis"]
    thermal_interp = [m for m in all_metrics
                      if m.get("target") == "thermal" and m.get("approach") == "interp"]

    results = {}
    if thermal_asis and thermal_interp:
        asis_acc = [m["metrics"].get("accuracy", 0) for m in thermal_asis]
        interp_acc = [m["metrics"].get("accuracy", 0) for m in thermal_interp]
        if len(asis_acc) >= 2 and len(interp_acc) >= 2:
            stat, p = stats.mannwhitneyu(asis_acc, interp_acc, alternative="two-sided")
            results["thermal_asis_vs_interp"] = {
                "test": "Mann-Whitney U",
                "statistic": round(stat, 4),
                "p_value": round(p, 6),
                "significant": p < 0.05,
                "asis_mean": round(np.mean(asis_acc), 4),
                "interp_mean": round(np.mean(interp_acc), 4),
            }
            print(f"  Thermal as-is vs interp: p={p:.4f}")

    if results:
        path = METRICS_DIR / "statistical_comparison.json"
        path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
        print(f"  Saved -> {path.name}")


def print_summary():
    """Print a formatted summary of all model results."""
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)

    df = build_comparison_tables()
    if df is None or df.empty:
        print("No results to display.")
        return

    for target in df["target"].dropna().unique():
        subset = df[df["target"] == target].sort_values(
            by="accuracy" if "accuracy" in df.columns else "rmse",
            ascending=False if "accuracy" in df.columns else True,
        )
        print(f"\n--- {target.upper()} ---")
        for _, row in subset.iterrows():
            model = row.get("model", "?")
            approach = row.get("approach", "?")
            if "accuracy" in row:
                print(f"  {model:30s} ({approach:8s}) -- acc={row['accuracy']:.4f} F1={row.get('f1_macro', 0):.4f}")
            elif "rmse" in row:
                print(f"  {model:30s} ({approach:8s}) -- RMSE={row['rmse']:.4f} R2={row.get('r2', 0):.4f}")


def run_evaluation():
    """Run complete evaluation pipeline."""
    build_comparison_tables()
    statistical_model_comparison()
    print_summary()


if __name__ == "__main__":
    run_evaluation()
