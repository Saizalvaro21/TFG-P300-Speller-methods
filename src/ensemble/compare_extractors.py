"""
Compare ensemble (aggressive + xdawn) vs individual feature extractors.

Loads global_summary.csv from each extractor's outputs and produces:
  1. Per-study bar chart: AUC for ensemble vs aggressive vs xdawn
  2. Global scatterplot: ensemble AUC vs best individual AUC per subject
  3. Summary table: mean AUC per extractor across all studies
  4. Per-subject delta plot: how much the ensemble improves over each individual

Usage:
    python src/ensemble/compare_extractors.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
OUTPUTS_DIR = BASE_DIR / "Data" / "outputs"
PLOTS_DIR = BASE_DIR / "Results" / "new_plots" / "ensemble"

EXTRACTORS = {
    "xdawn_features": "xDawn",
    "p300_eegnet_agresive_finetune": "Aggressive FT",
    "ensemble_aggressive_xdawn": "Ensemble",
}

GENERAL_TASK_MAP = {
    "StudyC": "CB", "StudyD": "RC", "StudyE": "CB", "StudyF": "CB",
    "StudyG": "CB", "StudyH": "CB", "StudyN": "CB", "StudyR": "CB",
    "StudyS1": "CB", "StudyS2": "CB",
}


def load_all_results():
    """Load global_summary.csv for each extractor across all studies."""
    frames = []
    for study_dir in sorted(OUTPUTS_DIR.iterdir()):
        if not study_dir.is_dir():
            continue
        study = study_dir.name
        for ext_dir, label in EXTRACTORS.items():
            csv = study_dir / ext_dir / "global_summary.csv"
            if not csv.exists():
                continue
            df = pd.read_csv(csv)
            df["study"] = study
            df["extractor"] = label
            # Remap 'general' task
            if study in GENERAL_TASK_MAP:
                df.loc[df["task"] == "general", "task"] = GENERAL_TASK_MAP[study]
            frames.append(df)
    if not frames:
        raise RuntimeError("No results found. Run ensemble_train_eval.py first.")
    return pd.concat(frames, ignore_index=True)


def plot_per_study_comparison(df):
    """Bar chart: mean AUC per study for each extractor."""
    studies = sorted(df["study"].unique())
    labels = list(EXTRACTORS.values())
    colors = ["#DD8452", "#C44E52", "#4C72B0"]

    data = {}
    for label in labels:
        vals = []
        for s in studies:
            sub = df[(df["study"] == s) & (df["extractor"] == label)]
            vals.append(sub["test_auc"].mean() if not sub.empty else np.nan)
        data[label] = vals

    n = len(labels)
    x = np.arange(len(studies))
    w = 0.8 / n

    fig, ax = plt.subplots(figsize=(16, 6))
    for i, (label, color) in enumerate(zip(labels, colors)):
        bars = ax.bar(x + i * w, data[label], w, label=label, color=color)
        for bar, v in zip(bars, data[label]):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=6, rotation=90)

    ax.set_xticks(x + w * (n - 1) / 2)
    ax.set_xticklabels(studies, rotation=45, ha="right")
    ax.set_ylabel("Mean Test AUC")
    ax.set_title("Ensemble vs Individual Extractors (per study)")
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ensemble_vs_individual_per_study.png", dpi=150)
    plt.close(fig)


def plot_ensemble_vs_best_scatter(df):
    """Scatterplot: ensemble AUC vs best-of(aggressive, xdawn) per subject-task."""
    merge_cols = ["study", "subject", "task"]
    ens = df[df["extractor"] == "Ensemble"][merge_cols + ["test_auc"]].rename(
        columns={"test_auc": "auc_ensemble"})
    agg = df[df["extractor"] == "Aggressive FT"][merge_cols + ["test_auc"]].rename(
        columns={"test_auc": "auc_aggressive"})
    xdw = df[df["extractor"] == "xDawn"][merge_cols + ["test_auc"]].rename(
        columns={"test_auc": "auc_xdawn"})

    merged = ens.merge(agg, on=merge_cols, how="inner").merge(xdw, on=merge_cols, how="inner")
    if merged.empty:
        print("  No overlapping data for scatter plot.")
        return

    merged["auc_best_individual"] = merged[["auc_aggressive", "auc_xdawn"]].max(axis=1)

    studies = sorted(merged["study"].unique())
    cmap = plt.colormaps.get_cmap("tab10").resampled(len(studies))
    study_colors = {s: cmap(i) for i, s in enumerate(studies)}

    fig, ax = plt.subplots(figsize=(7, 7))
    for study in studies:
        sub = merged[merged["study"] == study]
        ax.scatter(sub["auc_best_individual"], sub["auc_ensemble"],
                   label=study, color=study_colors[study],
                   edgecolors="k", linewidths=0.3, s=40, alpha=0.8)

    lo = min(merged["auc_best_individual"].min(), merged["auc_ensemble"].min()) - 0.02
    hi = max(merged["auc_best_individual"].max(), merged["auc_ensemble"].max()) + 0.02
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8, alpha=0.5, label="y = x")

    ax.set_xlabel("Best Individual AUC (max of Aggressive FT, xDawn)")
    ax.set_ylabel("Ensemble AUC")
    ax.set_title("Ensemble vs Best Individual Extractor")
    ax.legend(fontsize=7, loc="lower right")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ensemble_vs_best_individual_scatter.png", dpi=150)
    plt.close(fig)


def plot_delta_histogram(df):
    """Histogram of AUC improvement: ensemble - best individual."""
    merge_cols = ["study", "subject", "task"]
    ens = df[df["extractor"] == "Ensemble"][merge_cols + ["test_auc"]].rename(
        columns={"test_auc": "auc_ensemble"})
    agg = df[df["extractor"] == "Aggressive FT"][merge_cols + ["test_auc"]].rename(
        columns={"test_auc": "auc_aggressive"})
    xdw = df[df["extractor"] == "xDawn"][merge_cols + ["test_auc"]].rename(
        columns={"test_auc": "auc_xdawn"})

    merged = ens.merge(agg, on=merge_cols, how="inner").merge(xdw, on=merge_cols, how="inner")
    if merged.empty:
        return

    merged["delta_vs_aggressive"] = merged["auc_ensemble"] - merged["auc_aggressive"]
    merged["delta_vs_xdawn"] = merged["auc_ensemble"] - merged["auc_xdawn"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, col, label, color in [
        (axes[0], "delta_vs_aggressive", "Ensemble - Aggressive FT", "#C44E52"),
        (axes[1], "delta_vs_xdawn", "Ensemble - xDawn", "#DD8452"),
    ]:
        vals = merged[col].dropna()
        ax.hist(vals, bins=30, color=color, edgecolor="k", linewidth=0.5, alpha=0.8)
        ax.axvline(0, color="k", linestyle="--", linewidth=0.8)
        ax.axvline(vals.mean(), color="blue", linestyle="-", linewidth=1.5,
                   label=f"mean = {vals.mean():.4f}")
        n_pos = (vals > 0).sum()
        n_neg = (vals < 0).sum()
        ax.set_xlabel("AUC Delta")
        ax.set_ylabel("Count")
        ax.set_title(f"{label}\n(improved: {n_pos}, worsened: {n_neg})")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("Ensemble AUC Improvement over Individual Extractors", fontsize=13)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ensemble_delta_histogram.png", dpi=150)
    plt.close(fig)


def plot_summary_table(df):
    """Summary table as a figure: mean AUC per extractor across all studies."""
    summary = df.groupby("extractor")["test_auc"].agg(["mean", "std", "count"])
    summary = summary.reindex(list(EXTRACTORS.values())).dropna(subset=["mean"])

    fig, ax = plt.subplots(figsize=(6, 2.5))
    ax.axis("off")

    table_data = []
    for ext in summary.index:
        row = summary.loc[ext]
        table_data.append([
            ext,
            f"{row['mean']:.4f}",
            f"{row['std']:.4f}",
            f"{int(row['count'])}",
        ])

    table = ax.table(
        cellText=table_data,
        colLabels=["Extractor", "Mean AUC", "Std AUC", "N"],
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    # Highlight best mean AUC
    best_idx = summary["mean"].idxmax()
    best_row = list(summary.index).index(best_idx)
    for col in range(4):
        table[best_row + 1, col].set_facecolor("#d4edda")

    ax.set_title("Global Summary: Mean Test AUC per Extractor", fontsize=12, pad=20)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ensemble_summary_table.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_paired_comparison(df):
    """Paired line plot: for each subject, show AUC across the three extractors."""
    merge_cols = ["study", "subject", "task"]
    ens = df[df["extractor"] == "Ensemble"][merge_cols + ["test_auc"]].rename(
        columns={"test_auc": "auc_ensemble"})
    agg = df[df["extractor"] == "Aggressive FT"][merge_cols + ["test_auc"]].rename(
        columns={"test_auc": "auc_aggressive"})
    xdw = df[df["extractor"] == "xDawn"][merge_cols + ["test_auc"]].rename(
        columns={"test_auc": "auc_xdawn"})

    merged = ens.merge(agg, on=merge_cols, how="inner").merge(xdw, on=merge_cols, how="inner")
    if merged.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    x_pos = [0, 1, 2]
    labels = ["xDawn", "Aggressive FT", "Ensemble"]

    for _, row in merged.iterrows():
        ax.plot(x_pos, [row["auc_xdawn"], row["auc_aggressive"], row["auc_ensemble"]],
                "o-", color="gray", alpha=0.15, markersize=2)

    # Overlay means
    means = [merged["auc_xdawn"].mean(), merged["auc_aggressive"].mean(),
             merged["auc_ensemble"].mean()]
    ax.plot(x_pos, means, "s-", color="red", markersize=10, linewidth=2.5,
            label=f"Mean: {means[0]:.3f} / {means[1]:.3f} / {means[2]:.3f}", zorder=5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Test AUC")
    ax.set_title("Paired Comparison: AUC per Subject across Extractors")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "ensemble_paired_comparison.png", dpi=150)
    plt.close(fig)


def print_text_summary(df):
    """Print a concise text summary to stdout."""
    print(f"\n{'='*60}")
    print("  ENSEMBLE COMPARISON SUMMARY")
    print(f"{'='*60}")

    for label in EXTRACTORS.values():
        sub = df[df["extractor"] == label]
        if sub.empty:
            print(f"\n  {label}: no data")
            continue
        print(f"\n  {label}:")
        print(f"    N subjects:  {len(sub)}")
        print(f"    Mean AUC:    {sub['test_auc'].mean():.4f} +/- {sub['test_auc'].std():.4f}")
        print(f"    Median AUC:  {sub['test_auc'].median():.4f}")
        print(f"    Min / Max:   {sub['test_auc'].min():.4f} / {sub['test_auc'].max():.4f}")

    # Per-study breakdown
    print(f"\n  Per-study mean AUC:")
    pivot = df.groupby(["study", "extractor"])["test_auc"].mean().unstack(fill_value=np.nan)
    pivot = pivot.reindex(columns=list(EXTRACTORS.values()))
    print(pivot.to_string(float_format="%.4f"))
    print()


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_all_results()

    has_ensemble = "Ensemble" in df["extractor"].values

    print_text_summary(df)
    plot_per_study_comparison(df)
    plot_summary_table(df)

    if has_ensemble:
        plot_ensemble_vs_best_scatter(df)
        plot_delta_histogram(df)
        plot_paired_comparison(df)
    else:
        print("\n  [INFO] No ensemble results found yet.")
        print("  Run ensemble_train_eval.py first to generate ensemble data.")
        print("  (xdawn .npz features must be available — install git-lfs and run 'git lfs pull')")

    print(f"\nPlots saved to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
