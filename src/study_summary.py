"""
Generates per-study summary statistics from the Data/outputs/ directory:
  1. Mean extractor AUC (eegnet, xdawn, 64win)
  2. Mean task AUC (CB, RD, RC)
  3. Average classifier AUC (lr, svc, knn, dt, lda)
  4. Number of classifier wins
  5. Information Transfer Rate (ITR) using per-subject timing from EDF data
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "Data" / "outputs"
PLOTS_DIR = BASE_DIR / "Results" / "new_plots"
TIMING_FILE = BASE_DIR / "Data" / "subject_times.csv"
EXTRACTORS = ["64win_features", "eegnet_features", "xdawn_features",
              "P3Eegnet_features", "eegnet_finetuned_features",
              "p300_eegnet_agresive_finetune",
              "ensemble_aggressive_xdawn"]

# Mapping: what the 'general' task actually represents in each study
GENERAL_TASK_MAP = {
    "StudyC": "CB",
    "StudyD": "RC",
    "StudyE": "CB",
    "StudyF": "CB",
    "StudyG": "CB",
    "StudyH": "CB",
    "StudyN": "CB",
    "StudyR": "CB",
    "StudyS1": "CB",
    "StudyS2": "CB",
}


# Number of graphemes per study (36 for B, J, L, N; 72 for the rest)
GRAPHEMES = {
    "StudyB": 36, "StudyJ": 36, "StudyL": 36, "StudyN": 36,
}
DEFAULT_GRAPHEMES = 72

# Fallback when no per-subject timing data is available.
# Derived from the original hardcoded formula: T = 2.5 + 2.1*1 = 4.6 s
DEFAULT_TIME_PER_CHAR_S = 4.6


def load_timing_data():
    """Load per-subject timing data extracted from EDF files.

    Returns a DataFrame or None if the file does not exist.
    Run ``python extract_edf_times.py`` to generate it.
    """
    if not TIMING_FILE.exists():
        return None
    return pd.read_csv(TIMING_FILE)


def build_timing_lookup(timing_df):
    """Build a hierarchical lookup: (study, subject, task) -> time_per_char_s.

    Lookup order:
      1. Exact (study, subject, task) match
      2. (study, subject, "general")  -- general timing for that subject
      3. Study-wide mean
      4. Returns None (caller should use DEFAULT_TIME_PER_CHAR_S)
    """
    if timing_df is None or timing_df.empty:
        return None

    specific = {}   # (study, subject, task) -> T
    general = {}    # (study, subject) -> T  (from "general" rows)
    study_mean = {} # study -> mean T

    for _, row in timing_df.iterrows():
        specific[(row["study"], row["subject"], row["task"])] = row["time_per_char_s"]
        if row["task"] == "general":
            general[(row["study"], row["subject"])] = row["time_per_char_s"]

    for study, grp in timing_df.groupby("study"):
        study_mean[study] = grp["time_per_char_s"].mean()

    def _lookup(study, subject, task):
        t = specific.get((study, subject, task))
        if t is not None:
            return t
        t = general.get((study, subject))
        if t is not None:
            return t
        return study_mean.get(study)

    return _lookup


def compute_itr(accuracy, g, time_per_char_s):
    """Compute ITR in bits/min using the Wolpaw formula.

    B = log2(N) + P*log2(P) + (1-P)*log2((1-P)/(N-1))   [bits/selection]
    ITR = B * 60 / T                                       [bits/min]

    Parameters
    ----------
    accuracy : float or array-like
        Classification accuracy P (0 to 1).
    g : int
        Number of possible selections N (graphemes in the speller matrix).
    time_per_char_s : float or array-like
        Time per character selection T in seconds.
    """
    a = np.clip(accuracy, 1e-10, 1 - 1e-10)
    bits = (1 - a) * np.log2((1 - a) / (g - 1)) + a * np.log2(a) + np.log2(g)
    return 60 * bits / time_per_char_s


def normalise_tasks(df):
    """Collapse task variants: CB* -> CB, AD* -> AD."""
    if "task" not in df.columns:
        return df
    df = df.copy()
    df.loc[df["task"].str.startswith("CB"), "task"] = "CB"
    df.loc[df["task"].str.startswith("AD"), "task"] = "AD"
    return df


def remap_general(df, study_name):
    """Replace 'general' with the actual task label and drop duplicates."""
    if study_name not in GENERAL_TASK_MAP:
        return df
    df = df.copy()
    df.loc[df["task"] == "general", "task"] = GENERAL_TASK_MAP[study_name]
    # Keep original specific-task rows over remapped ones
    dedup_cols = [c for c in ["subject", "task", "extractor", "model"] if c in df.columns]
    df = df.drop_duplicates(subset=dedup_cols, keep="first")
    return df


def load_global_summaries(study_path):
    """Load global_summary.csv from each extractor, tagged with extractor name."""
    frames = []
    for ext in EXTRACTORS:
        csv_path = study_path / ext / "global_summary.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df["extractor"] = ext.replace("_features", "")
            df = normalise_tasks(df)
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_cv_results(study_path):
    """Load all *_results_cv.csv files from every extractor/task subdirectory."""
    frames = []
    for ext in EXTRACTORS:
        ext_dir = study_path / ext
        if not ext_dir.exists():
            continue
        for csv_file in ext_dir.rglob("*_results_cv.csv"):
            df = pd.read_csv(csv_file)
            df["extractor"] = ext.replace("_features", "")
            df = normalise_tasks(df)
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def analyse_study(study_path, timing_lookup=None):
    """Compute the 5 summary metrics for a single study."""
    study_name = study_path.name
    gs = load_global_summaries(study_path)
    cv = load_cv_results(study_path)

    if gs.empty:
        return None

    # Remap 'general' to actual task label where known
    gs = remap_general(gs, study_name)
    cv = remap_general(cv, study_name)

    # 1. Mean extractor AUC
    if study_name in GENERAL_TASK_MAP:
        # general has been remapped - use all rows
        extractor_auc = gs.groupby("extractor")["test_auc"].mean()
    else:
        # use 'general' rows (common across all extractors)
        gs_general = gs[gs["task"] == "general"]
        extractor_auc = gs_general.groupby("extractor")["test_auc"].mean()

    # 2. Mean task AUC - exclude 'general' (only remains in unmapped studies)
    gs_tasks = gs[gs["task"] != "general"]
    if gs_tasks.empty:
        task_auc = gs.groupby("task")["test_auc"].mean()
    else:
        task_auc = gs_tasks.groupby("task")["test_auc"].mean()

    # 3. Average classifier AUC (from cross-validation results)
    classifier_auc = pd.Series(dtype=float)
    if not cv.empty:
        cv_tasks = cv[cv["task"] != "general"]
        if cv_tasks.empty:
            cv_tasks = cv
        classifier_auc = cv_tasks.groupby("model")["cv_best_roc_auc"].mean()

    # 4. Number of classifier wins
    gs_wins = gs[gs["task"] != "general"] if not gs[gs["task"] != "general"].empty else gs
    classifier_wins = gs_wins["winner"].value_counts()

    # 5. ITR (bits/min) from test_acc_opt, using per-subject timing
    gs_itr = gs[gs["task"] != "general"] if not gs[gs["task"] != "general"].empty else gs
    g = GRAPHEMES.get(study_name, DEFAULT_GRAPHEMES)
    mean_time = DEFAULT_TIME_PER_CHAR_S
    if "test_acc_opt" in gs_itr.columns:
        gs_itr = gs_itr.copy()

        # Look up per-subject time_per_char_s from EDF timing data
        if timing_lookup is not None:
            gs_itr["time_per_char_s"] = gs_itr.apply(
                lambda row: timing_lookup(study_name, row["subject"], row["task"]),
                axis=1,
            )
            gs_itr["time_per_char_s"] = gs_itr["time_per_char_s"].fillna(
                DEFAULT_TIME_PER_CHAR_S
            )
        else:
            gs_itr["time_per_char_s"] = DEFAULT_TIME_PER_CHAR_S

        mean_time = gs_itr["time_per_char_s"].mean()
        gs_itr["itr"] = compute_itr(
            gs_itr["test_acc_opt"], g, gs_itr["time_per_char_s"]
        )
        task_itr = gs_itr.groupby("task")["itr"].mean()
        extractor_itr = gs_itr.groupby("extractor")["itr"].mean()
    else:
        task_itr = pd.Series(dtype=float)
        extractor_itr = pd.Series(dtype=float)

    return {
        "extractor_auc": extractor_auc,
        "task_auc": task_auc,
        "classifier_auc": classifier_auc,
        "classifier_wins": classifier_wins,
        "task_itr": task_itr,
        "extractor_itr": extractor_itr,
        "mean_time_per_char_s": mean_time,
    }


def plot_extractor_auc(all_results):
    """Bar chart: mean extractor AUC per study."""
    studies = list(all_results.keys())
    extractors = ["64win", "eegnet", "xdawn", "P3Eegnet", "eegnet_finetuned",
                   "p300_eegnet_agresive_finetune", "ensemble_aggressive_xdawn"]
    data = {ext: [all_results[s]["extractor_auc"].get(ext, np.nan) for s in studies]
            for ext in extractors}

    n_ext = len(extractors)
    x = np.arange(len(studies))
    w = 0.8 / n_ext
    fig, ax = plt.subplots(figsize=(16, 5))
    for i, ext in enumerate(extractors):
        ax.bar(x + i * w, data[ext], w, label=ext)

    ax.set_xticks(x + w * (n_ext - 1) / 2)
    ax.set_xticklabels(studies, rotation=45, ha="right")
    ax.set_ylabel("Mean Test AUC")
    ax.set_title("Mean Extractor AUC per Study")
    ax.set_ylim(0.6, 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "extractor_auc.png", dpi=150)
    plt.close(fig)


def plot_task_auc(all_results):
    """Bar chart: overall mean AUC for CB, RD, RC, AD across all studies."""
    tasks = ["CB", "RD", "RC", "AD"]
    task_values = {t: [] for t in tasks}
    for res in all_results.values():
        for t in tasks:
            if t in res["task_auc"].index:
                task_values[t].append(res["task_auc"][t])

    means = [np.mean(task_values[t]) for t in tasks]
    stds = [np.std(task_values[t]) for t in tasks]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(5, 5))
    bars = ax.bar(tasks, means, yerr=stds, capsize=5, color=colors[:len(tasks)], edgecolor="k", linewidth=0.5)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{m:.3f}", ha="center", va="bottom", fontsize=10)

    ax.set_ylabel("Mean Test AUC")
    ax.set_title("Mean Task AUC (across all studies)")
    ax.set_ylim(0.6, 1.0)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "task_auc.png", dpi=150)
    plt.close(fig)


def plot_classifier_auc(all_results):
    """Heatmap: mean classifier AUC across studies."""
    classifiers = ["lda", "lr", "svc", "knn", "dt"]
    studies = list(all_results.keys())
    data = np.full((len(studies), len(classifiers)), np.nan)
    for i, s in enumerate(studies):
        for j, c in enumerate(classifiers):
            data[i, j] = all_results[s]["classifier_auc"].get(c, np.nan)

    fig, ax = plt.subplots(figsize=(6, 8))
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", vmin=0.5, vmax=0.9)
    ax.set_xticks(range(len(classifiers)))
    ax.set_xticklabels([c.upper() for c in classifiers])
    ax.set_yticks(range(len(studies)))
    ax.set_yticklabels(studies)
    for i in range(len(studies)):
        for j in range(len(classifiers)):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Mean Classifier AUC (cv_best_roc_auc)")
    fig.colorbar(im, ax=ax, shrink=0.6, label="AUC")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "classifier_auc_heatmap.png", dpi=150)
    plt.close(fig)


def plot_extractor_vs_task(all_gs):
    """Grouped bar chart: mean AUC for each extractor x task (CB, RD, RC) combo."""
    tasks = ["CB", "RD", "RC", "AD"]
    extractors = ["64win", "eegnet", "xdawn", "P3Eegnet", "eegnet_finetuned",
                   "p300_eegnet_agresive_finetune", "ensemble_aggressive_xdawn"]
    df = all_gs[all_gs["task"].isin(tasks)].copy()

    pivot = df.groupby(["extractor", "task"])["test_auc"].mean().unstack(fill_value=np.nan)
    pivot = pivot.reindex(index=extractors, columns=tasks)

    n_tasks = len(tasks)
    x = np.arange(len(extractors))
    w = 0.8 / n_tasks
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, task in enumerate(tasks):
        vals = pivot[task].values
        bars = ax.bar(x + i * w, vals, w, label=task, color=colors[i])
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x + w * (n_tasks - 1) / 2)
    ax.set_xticklabels(extractors, rotation=30, ha="right")
    ax.set_ylabel("Mean Test AUC")
    ax.set_title("Extractor vs Task AUC (across all studies)")
    ax.set_ylim(0.6, 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "extractor_vs_task.png", dpi=150)
    plt.close(fig)


def plot_classifier_wins(all_results):
    """Stacked bar chart: classifier wins per study."""
    classifiers = ["lda", "lr", "svc", "dt", "knn"]
    studies = list(all_results.keys())
    data = {c: [all_results[s]["classifier_wins"].get(c, 0) for s in studies]
            for c in classifiers}

    fig, ax = plt.subplots(figsize=(12, 5))
    bottom = np.zeros(len(studies))
    for clf in classifiers:
        vals = np.array(data[clf], dtype=float)
        ax.bar(studies, vals, bottom=bottom, label=clf.upper())
        bottom += vals

    ax.set_xticklabels(studies, rotation=45, ha="right")
    ax.set_ylabel("Number of Wins")
    ax.set_title("Classifier Wins per Study")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "classifier_wins.png", dpi=150)
    plt.close(fig)


def plot_itr(all_results):
    """Bar chart: mean ITR (bits/min) per study, grouped by extractor.

    Annotates each study with the time-per-char used for the ITR calculation.
    """
    studies = list(all_results.keys())
    extractors = ["64win", "eegnet", "xdawn", "P3Eegnet", "eegnet_finetuned",
                   "p300_eegnet_agresive_finetune", "ensemble_aggressive_xdawn"]
    data = {ext: [all_results[s]["extractor_itr"].get(ext, np.nan) for s in studies]
            for ext in extractors}

    n_ext = len(extractors)
    x = np.arange(len(studies))
    w = 0.8 / n_ext
    fig, ax = plt.subplots(figsize=(16, 6))
    for i, ext in enumerate(extractors):
        ax.bar(x + i * w, data[ext], w, label=ext)

    ax.set_xticks(x + w * (n_ext - 1) / 2)

    # Build x-tick labels with time-per-char annotation
    tick_labels = []
    for s in studies:
        t = all_results[s].get("mean_time_per_char_s", DEFAULT_TIME_PER_CHAR_S)
        tick_labels.append(f"{s}\n(T={t:.1f}s)")
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8)

    ax.set_ylabel("Mean ITR (bits/min)")
    ax.set_title("Information Transfer Rate per Study  (Wolpaw formula, per-subject timing)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "itr.png", dpi=150)
    plt.close(fig)


def plot_eegnet_comparison(all_results):
    """Bar chart comparing P3Eegnet, eegnet_finetuned, and aggressive finetuned AUC per study."""
    studies = list(all_results.keys())
    extractors = ["P3Eegnet", "eegnet_finetuned", "p300_eegnet_agresive_finetune"]
    labels = ["P3Eegnet", "EEGNet Finetuned", "EEGNet Aggressive Finetune"]
    colors = ["#4C72B0", "#55A868", "#C44E52"]

    data = {ext: [all_results[s]["extractor_auc"].get(ext, np.nan) for s in studies]
            for ext in extractors}

    n_ext = len(extractors)
    x = np.arange(len(studies))
    w = 0.8 / n_ext
    fig, ax = plt.subplots(figsize=(14, 6))
    for i, (ext, label, color) in enumerate(zip(extractors, labels, colors)):
        bars = ax.bar(x + i * w, data[ext], w, label=label, color=color)
        for bar, v in zip(bars, data[ext]):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_xticks(x + w * (n_ext - 1) / 2)
    ax.set_xticklabels(studies, rotation=45, ha="right")
    ax.set_ylabel("Mean Test AUC")
    ax.set_title("EEGNet Variants Comparison: P3Eegnet vs Finetuned vs Aggressive Finetune")
    ax.set_ylim(0.6, 1.0)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "eegnet_comparison.png", dpi=150)
    plt.close(fig)


def plot_aggressive_vs_xdawn_scatter(all_gs):
    """Scatterplot: p300_eegnet_agresive_finetune AUC vs xdawn AUC per subject-task."""
    ext_a = "p300_eegnet_agresive_finetune"
    ext_b = "xdawn"

    df = all_gs[all_gs["task"] != "general"].copy()
    if df.empty:
        df = all_gs.copy()

    # Pivot to get one row per (study, subject, task) with both extractors as columns
    merge_cols = ["study", "subject", "task"]
    df_a = df[df["extractor"] == ext_a][merge_cols + ["test_auc"]].rename(columns={"test_auc": "auc_aggressive"})
    df_b = df[df["extractor"] == ext_b][merge_cols + ["test_auc"]].rename(columns={"test_auc": "auc_xdawn"})
    merged = pd.merge(df_a, df_b, on=merge_cols, how="inner")

    if merged.empty:
        print("  [WARNING] No overlapping subjects for aggressive-finetune vs xdawn scatter.")
        return

    studies = sorted(merged["study"].unique())
    cmap = plt.cm.get_cmap("tab10", len(studies))
    study_colors = {s: cmap(i) for i, s in enumerate(studies)}

    fig, ax = plt.subplots(figsize=(7, 7))

    for study in studies:
        sub = merged[merged["study"] == study]
        ax.scatter(sub["auc_xdawn"], sub["auc_aggressive"], label=study,
                   color=study_colors[study], edgecolors="k", linewidths=0.3,
                   s=50, alpha=0.8)

    # Diagonal reference line
    lo = min(merged["auc_xdawn"].min(), merged["auc_aggressive"].min()) - 0.02
    hi = max(merged["auc_xdawn"].max(), merged["auc_aggressive"].max()) + 0.02
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=0.8, alpha=0.5, label="y = x")

    ax.set_xlabel("xDawn AUC")
    ax.set_ylabel("P300 EEGNet Aggressive Finetune AUC")
    ax.set_title("xDawn vs P300 Aggressive Finetune (per subject)")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "aggressive_vs_xdawn_scatter.png", dpi=150)
    plt.close(fig)


def plot_classifier_vs_extractor(all_gs, all_cv):
    """Heatmap: which classifiers win most often for each extractor,
    plus mean CV AUC per classifier from per-subject results."""
    if all_gs.empty or "winner" not in all_gs.columns:
        return

    df = all_gs[all_gs["task"] != "general"].copy()
    if df.empty:
        df = all_gs.copy()

    extractors = ["64win", "eegnet", "xdawn", "P3Eegnet", "eegnet_finetuned",
                   "p300_eegnet_agresive_finetune"]
    classifiers = ["dt", "knn", "lda", "lr", "svc"]

    # Keep only extractors that exist in the data
    extractors = [e for e in extractors if e in df["extractor"].unique()]

    # Panel 1: Win-rate (%) per classifier for each extractor
    ct = pd.crosstab(df["extractor"], df["winner"], normalize="index") * 100
    ct = ct.reindex(index=extractors, columns=classifiers, fill_value=0)

    # Zero out svc-p300_eegnet_agresive_finetune (only 4 subjects from StudyA)
    if "p300_eegnet_agresive_finetune" in ct.index and "svc" in ct.columns:
        ct.loc["p300_eegnet_agresive_finetune", "svc"] = 0

    # Panel 2: Mean CV AUC per classifier x extractor (from per-subject results_cv)
    cv_df = all_cv[all_cv["task"] != "general"].copy() if not all_cv.empty else all_cv
    if cv_df.empty:
        cv_df = all_cv.copy()
    auc_pivot = cv_df.groupby(["extractor", "model"])["cv_best_roc_auc"].mean().unstack(fill_value=np.nan)
    auc_pivot = auc_pivot.reindex(index=extractors, columns=classifiers)

    # Zero out svc-p300_eegnet_agresive_finetune (only 4 subjects from StudyA)
    if "p300_eegnet_agresive_finetune" in auc_pivot.index and "svc" in auc_pivot.columns:
        auc_pivot.loc["p300_eegnet_agresive_finetune", "svc"] = np.nan

    fig, axes = plt.subplots(1, 2, figsize=(16, max(4, len(extractors) * 0.8)))

    # Left: win rate heatmap
    ax = axes[0]
    im = ax.imshow(ct.values, aspect="auto", cmap="YlGnBu", vmin=0, vmax=ct.values.max())
    ax.set_xticks(range(len(classifiers)))
    ax.set_xticklabels([c.upper() for c in classifiers])
    ax.set_yticks(range(len(extractors)))
    ax.set_yticklabels(extractors)
    for i in range(len(extractors)):
        for j in range(len(classifiers)):
            ax.text(j, i, f"{ct.values[i, j]:.1f}%", ha="center", va="center", fontsize=8)
    ax.set_title("Classifier Win Rate (%) per Extractor")
    fig.colorbar(im, ax=ax, shrink=0.6, label="%")

    # Right: mean CV AUC per classifier x extractor
    ax = axes[1]
    vals = auc_pivot.values
    im2 = ax.imshow(vals, aspect="auto", cmap="YlOrRd", vmin=np.nanmin(vals), vmax=np.nanmax(vals))
    ax.set_xticks(range(len(classifiers)))
    ax.set_xticklabels([c.upper() for c in classifiers])
    ax.set_yticks(range(len(extractors)))
    ax.set_yticklabels(extractors)
    for i in range(len(extractors)):
        for j in range(len(classifiers)):
            v = vals[i, j]
            if np.isnan(v):
                ax.text(j, i, "-", ha="center", va="center", fontsize=8, color="gray")
            else:
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8)
    ax.set_title("Mean Classifier AUC per Extractor")
    fig.colorbar(im2, ax=ax, shrink=0.6, label="AUC")

    fig.suptitle("Classifier vs Feature Extractor Affinity", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "classifier_vs_extractor.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load per-subject timing extracted from EDF files (if available)
    timing_df = load_timing_data()
    timing_lookup = build_timing_lookup(timing_df)
    if timing_df is not None:
        print(f"Loaded timing data from {TIMING_FILE} "
              f"({len(timing_df)} records, "
              f"{timing_df['study'].nunique()} studies)")
    else:
        print(f"WARNING: {TIMING_FILE} not found. "
              f"Using default T={DEFAULT_TIME_PER_CHAR_S}s for ITR. "
              f"Run extract_edf_times.py to generate it.")

    studies = sorted(
        [d for d in OUTPUTS_DIR.iterdir() if d.is_dir()],
        key=lambda p: p.name,
    )

    all_results = {}
    all_gs_frames = []
    all_cv_frames = []
    for study_dir in studies:
        result = analyse_study(study_dir, timing_lookup=timing_lookup)
        if result is None:
            continue
        name = study_dir.name
        all_results[name] = result
        gs = load_global_summaries(study_dir)
        if not gs.empty:
            gs = remap_general(gs, name)
            gs["study"] = name
            all_gs_frames.append(gs)
        cv = load_cv_results(study_dir)
        if not cv.empty:
            cv = remap_general(cv, name)
            cv["study"] = name
            all_cv_frames.append(cv)

        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")

        print("\n  1) Mean Extractor AUC (test_auc):")
        for ext, auc in result["extractor_auc"].items():
            print(f"     {ext:>35s}: {auc:.4f}")

        print("\n  2) Mean Task AUC (test_auc):")
        for task, auc in result["task_auc"].items():
            print(f"     {task:>20s}: {auc:.4f}")

        print("\n  3) Average Classifier AUC (cv_best_roc_auc):")
        for clf, auc in result["classifier_auc"].items():
            print(f"     {clf:>5s}: {auc:.4f}")

        print("\n  4) Classifier Wins:")
        for clf, count in result["classifier_wins"].items():
            print(f"     {clf:>5s}: {count}")

        print(f"\n  5) Mean ITR (bits/min)  "
              f"[T={result['mean_time_per_char_s']:.2f}s/char]:")
        print("     By task:")
        for task, itr in result["task_itr"].items():
            print(f"     {task:>20s}: {itr:.4f}")
        print("     By extractor:")
        for ext, itr in result["extractor_itr"].items():
            print(f"     {ext:>35s}: {itr:.4f}")

    print()

    all_gs = pd.concat(all_gs_frames, ignore_index=True)
    all_cv = pd.concat(all_cv_frames, ignore_index=True) if all_cv_frames else pd.DataFrame()

    # Generate plots
    plot_extractor_auc(all_results)
    plot_task_auc(all_results)
    plot_extractor_vs_task(all_gs)
    plot_classifier_auc(all_results)
    plot_classifier_wins(all_results)
    plot_itr(all_results)
    plot_eegnet_comparison(all_results)
    plot_classifier_vs_extractor(all_gs, all_cv)
    plot_aggressive_vs_xdawn_scatter(all_gs)
    print(f"Plots saved to {PLOTS_DIR}/")


if __name__ == "__main__":
    main()
