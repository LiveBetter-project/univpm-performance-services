"""Publication-quality figure generation for BC4 ML pipeline.

Generates model comparison plots, training history curves,
Optuna visualization, and a summary dashboard.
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

from config import METRICS_DIR, HISTORY_DIR, FIGURES_DIR

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="Set2")
FIG_DPI = 300


def _save_fig(fig, name):
    """Save figure as PNG + SVG."""
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure saved -> {name}.png/.svg")


def _load_metrics_csv():
    """Load the all-models summary CSV."""
    path = METRICS_DIR / "all_models_summary.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


# -- Model comparison figures -------------------------------------------------

def plot_model_comparison_thermal():
    """Grouped bar chart comparing thermal classification models."""
    print("\n=== Model comparison: thermal ===")
    df = _load_metrics_csv()
    if df is None or df.empty:
        print("  No metrics found.")
        return

    thermal = df[df["target"] == "thermal"].copy()
    if thermal.empty:
        print("  No thermal metrics.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for i, metric in enumerate(["accuracy", "f1_macro"]):
        if metric not in thermal.columns:
            continue
        pivot = thermal.pivot_table(index="model", columns="approach",
                                    values=metric, aggfunc="first")
        pivot.plot.bar(ax=axes[i], edgecolor="white")
        axes[i].set_title(f"Thermal {metric.replace('_', ' ').title()}")
        axes[i].set_ylabel(metric)
        axes[i].set_xlabel("Model")
        axes[i].legend(title="Approach")
        axes[i].set_xticklabels(axes[i].get_xticklabels(), rotation=30, ha="right")

    plt.tight_layout()
    _save_fig(fig, "model_comparison_thermal")


def plot_model_comparison_energy():
    """Grouped bar chart comparing energy regression models."""
    print("\n=== Model comparison: energy ===")
    df = _load_metrics_csv()
    if df is None or df.empty:
        print("  No metrics found.")
        return

    energy = df[df["target"] == "energy"].copy()
    if energy.empty:
        print("  No energy metrics.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, metric in enumerate(["rmse", "mae", "r2"]):
        if metric not in energy.columns:
            continue
        energy_sorted = energy.sort_values(metric, ascending=(metric != "r2"))
        axes[i].barh(energy_sorted["model"], energy_sorted[metric],
                     color="steelblue", edgecolor="white")
        axes[i].set_title(f"Energy {metric.upper()}")
        axes[i].set_xlabel(metric)

    plt.tight_layout()
    _save_fig(fig, "model_comparison_energy")


def plot_confusion_matrices():
    """Plot confusion matrices for all classification models."""
    print("\n=== Confusion matrices ===")
    for f in sorted(METRICS_DIR.glob("thermal_*.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        cm = data.get("metrics", {}).get("confusion_matrix")
        if not cm:
            continue

        model_name = data.get("model_name", "unknown")
        approach = data.get("approach", "unknown")

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=True, yticklabels=True)
        ax.set_title(f"Confusion Matrix -- {model_name} ({approach})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        plt.tight_layout()
        _save_fig(fig, f"confusion_matrix_{approach}_{model_name}")


# -- Training history figures -------------------------------------------------

def plot_lstm_training_curves():
    """Plot DL model loss and metric curves from training history."""
    print("\n=== DL training curves ===")
    for f in sorted(HISTORY_DIR.glob("*_dl_history.csv")):
        df = pd.read_csv(f)
        stem = f.stem.replace("_dl_history", "")

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Loss curve
        axes[0].plot(df["epoch"], df["train_loss"], label="Train", color="steelblue")
        axes[0].plot(df["epoch"], df["val_loss"], label="Validation", color="darkorange")
        axes[0].set_title(f"DL Loss -- {stem}")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()

        # Metric curve
        if "val_metric" in df.columns and df["val_metric"].notna().any():
            axes[1].plot(df["epoch"], df["train_metric"], label="Train", color="steelblue")
            axes[1].plot(df["epoch"], df["val_metric"], label="Validation", color="darkorange")
            axes[1].set_title(f"DL Metric -- {stem}")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("Metric")
            axes[1].legend()

        plt.tight_layout()
        _save_fig(fig, f"dl_loss_curve_{stem}")


def plot_optuna_history():
    """Plot Optuna optimization history and parameter importance."""
    print("\n=== Optuna visualization ===")
    try:
        import optuna
        import pickle
    except ImportError:
        print("  Optuna not available.")
        return

    for f in sorted((HISTORY_DIR).glob("*_optuna_best.json")):
        data = json.loads(f.read_text(encoding="utf-8"))
        target = data.get("target", "unknown")
        approach = data.get("approach", "unknown")
        stem = f"{target}_{approach}"

        # Load study
        study_path = (FIGURES_DIR.parent / "models" / f"{stem}_optuna_study.pkl")
        if not study_path.exists():
            continue

        with open(study_path, "rb") as pf:
            study = pickle.load(pf)

        # Optimization history
        try:
            fig = optuna.visualization.matplotlib.plot_optimization_history(study)
            fig.set_size_inches(10, 5)
            fig.suptitle(f"Optuna History -- {stem}")
            plt.tight_layout()
            _save_fig(fig, f"optuna_optimization_history_{stem}")
        except Exception as e:
            print(f"  Optimization history failed: {e}")

        # Param importance
        try:
            fig = optuna.visualization.matplotlib.plot_param_importances(study)
            fig.set_size_inches(10, 5)
            fig.suptitle(f"Param Importance -- {stem}")
            plt.tight_layout()
            _save_fig(fig, f"optuna_param_importance_{stem}")
        except Exception as e:
            print(f"  Param importance failed: {e}")

        # Parallel coordinates
        try:
            fig = optuna.visualization.matplotlib.plot_parallel_coordinate(study)
            fig.set_size_inches(12, 5)
            fig.suptitle(f"Parallel Coordinates -- {stem}")
            plt.tight_layout()
            _save_fig(fig, f"optuna_parallel_coordinates_{stem}")
        except Exception as e:
            print(f"  Parallel coordinates failed: {e}")


# -- Summary dashboard --------------------------------------------------------

def plot_summary_dashboard():
    """Multi-panel summary figure with best models per target."""
    print("\n=== Summary dashboard ===")
    df = _load_metrics_csv()
    if df is None or df.empty:
        print("  No metrics found.")
        return

    fig = plt.figure(figsize=(18, 12))

    # Panel 1: Thermal accuracy comparison
    ax1 = fig.add_subplot(2, 3, 1)
    thermal = df[df["target"] == "thermal"]
    if not thermal.empty and "accuracy" in thermal.columns:
        for approach in thermal["approach"].unique():
            subset = thermal[thermal["approach"] == approach]
            ax1.barh(subset["model"], subset["accuracy"], label=approach)
        ax1.set_title("Thermal: Accuracy")
        ax1.legend()

    # Panel 2: Energy RMSE comparison
    ax2 = fig.add_subplot(2, 3, 2)
    energy = df[df["target"] == "energy"]
    if not energy.empty and "rmse" in energy.columns:
        energy_sorted = energy.sort_values("rmse")
        ax2.barh(energy_sorted["model"], energy_sorted["rmse"], color="darkorange")
        ax2.set_title("Energy: RMSE (lower is better)")

    # Panel 3: Energy R2 comparison
    ax3 = fig.add_subplot(2, 3, 3)
    if not energy.empty and "r2" in energy.columns:
        energy_sorted = energy.sort_values("r2", ascending=False)
        ax3.barh(energy_sorted["model"], energy_sorted["r2"], color="green")
        ax3.set_title("Energy: R2 (higher is better)")

    # Panel 4: LSTM training curve (if available)
    ax4 = fig.add_subplot(2, 3, 4)
    history_files = sorted(HISTORY_DIR.glob("*_dl_history.csv"))
    if history_files:
        h = pd.read_csv(history_files[0])
        ax4.plot(h["epoch"], h["train_loss"], label="Train Loss")
        ax4.plot(h["epoch"], h["val_loss"], label="Val Loss")
        ax4.set_title(f"DL Loss -- {history_files[0].stem.replace('_dl_history', '')}")
        ax4.legend()

    # Panel 5: Thermal F1 comparison
    ax5 = fig.add_subplot(2, 3, 5)
    if not thermal.empty and "f1_macro" in thermal.columns:
        for approach in thermal["approach"].unique():
            subset = thermal[thermal["approach"] == approach]
            ax5.barh(subset["model"], subset["f1_macro"], label=approach)
        ax5.set_title("Thermal: F1 (macro)")
        ax5.legend()

    # Panel 6: Summary text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis("off")
    summary_text = f"Total models: {len(df)}\n"
    summary_text += f"Targets: {df['target'].nunique()}\n"
    summary_text += f"Approaches: {df['approach'].nunique()}\n"
    if not thermal.empty and "accuracy" in thermal.columns:
        best_thermal = thermal.loc[thermal["accuracy"].idxmax()]
        summary_text += f"\nBest thermal: {best_thermal['model']} ({best_thermal['accuracy']:.4f})"
    if not energy.empty and "rmse" in energy.columns:
        best_energy = energy.loc[energy["rmse"].idxmin()]
        summary_text += f"\nBest energy: {best_energy['model']} (RMSE={best_energy['rmse']:.4f})"
    ax6.text(0.1, 0.5, summary_text, fontsize=12, family="monospace",
             verticalalignment="center")

    plt.suptitle("BC4 ML Pipeline -- Summary Dashboard", fontsize=16, y=1.01)
    plt.tight_layout()
    _save_fig(fig, "summary_dashboard")


# -- Main ---------------------------------------------------------------------

def run_all_figures():
    """Generate all figures."""
    print("=" * 60)
    print("Figure Generation")
    print("=" * 60)

    plot_model_comparison_thermal()
    plot_model_comparison_energy()
    plot_confusion_matrices()
    plot_lstm_training_curves()
    plot_optuna_history()
    plot_summary_dashboard()

    print("\n" + "=" * 60)
    print(f"All figures saved to {FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    run_all_figures()
