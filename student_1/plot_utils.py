import os
import pandas as pd
import missingno as msno
import matplotlib.pyplot as plt
import seaborn as sns


def _ensure_parent_dir(file_path):
    """Create the parent directory for a figure path if it does not exist."""
    parent_dir = os.path.dirname(file_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)


def plot_missingness_overview(df, prefix, output_dir="figures"):
    """Save missingno bar, matrix, and heatmap plots for a DataFrame."""
    os.makedirs(output_dir, exist_ok=True)

    plot_funcs = [
        ("bar", msno.bar),
        ("matrix", msno.matrix),
        ("heatmap", msno.heatmap),
    ]
    for suffix, plot_fn in plot_funcs:
        save_path = os.path.join(output_dir, f"{prefix}_{suffix}.png")
        plot_fn(df)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {save_path}")


def plot_outlier_cleaning_scatter(
    raw_df,
    cleaned_df,
    save_path="figures/outliers_scatter_before_after.png",
):
    """Save side-by-side Age vs. Annual_Income scatter plots before and after cleaning."""
    _ensure_parent_dir(save_path)

    raw_valid = raw_df[["Age", "Annual_Income"]].dropna()
    raw_sample = pd.concat([
        raw_valid.sample(n=min(15000, len(raw_valid)), random_state=42),
        raw_valid[
            (raw_valid["Age"] > 100)
            | (raw_valid["Age"] < 0)
            | (raw_valid["Annual_Income"] > 500000)
        ].head(500),
    ]).drop_duplicates()

    cleaned_valid = cleaned_df[["Age", "Annual_Income"]].dropna()
    cleaned_sample = cleaned_valid.sample(n=min(15000, len(cleaned_valid)), random_state=42)

    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

        axes[0].scatter(raw_sample["Age"], raw_sample["Annual_Income"], alpha=0.35, s=12, color="#d62728")
        axes[0].set_title("Before Cleaning (Raw Data): Age vs. Annual Income")
        axes[0].set_xlabel("Age")
        axes[0].set_ylabel("Annual Income")

        axes[1].scatter(cleaned_sample["Age"], cleaned_sample["Annual_Income"], alpha=0.35, s=12, color="#2ca02c")
        axes[1].set_title("After Cleaning (Domain Bounds + 3*IQR): Age vs. Annual Income")
        axes[1].set_xlabel("Age")
        axes[1].set_ylabel("Annual Income")

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Saved: {save_path}")


def plot_class_distribution_comparison(
    y_original,
    y_resampled,
    save_path="figures/class_distribution_smote.png",
):
    """Save side-by-side class distribution bar charts before and after SMOTE."""
    _ensure_parent_dir(save_path)

    class_order = ["Standard", "Poor", "Good"]
    orig_counts = y_original.value_counts().reindex(class_order)
    resampled_counts = y_resampled.value_counts().reindex(class_order)

    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
        colors = ["#4c72b0", "#dd8452", "#55a868"]

        panels = [
            (axes[0], orig_counts, f"Original Training Set (Imbalanced: {len(y_original):,})"),
            (axes[1], resampled_counts, f"Post-SMOTE Training Set (Balanced: {len(y_resampled):,})"),
        ]
        for ax, counts, title in panels:
            bars = ax.bar(counts.index, counts.values, color=colors)
            ax.set_title(title)
            ax.set_ylabel("Row Count")
            total = counts.sum()
            for bar, val in zip(bars, counts.values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 800,
                    f"{val:,}\n({val / total * 100:.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                )

        axes[0].set_ylim(0, max(resampled_counts.max(), orig_counts.max()) * 1.18)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Saved: {save_path}")


def plot_model_score_comparison(
    labels,
    accuracy_scores,
    f1_scores,
    title,
    save_path,
    ylim=(0.50, 0.88),
):
    """Save a grouped bar chart comparing Accuracy and F1-Macro across methods."""
    _ensure_parent_dir(save_path)

    with sns.axes_style("whitegrid"):
        fig, ax = plt.subplots(figsize=(7, 4.8))

        x = range(len(labels))
        bar_width = 0.35
        acc_bars = ax.bar([i - bar_width / 2 for i in x], accuracy_scores, width=bar_width, label="Accuracy", color="#4c72b0")
        f1_bars = ax.bar([i + bar_width / 2 for i in x], f1_scores, width=bar_width, label="F1-Macro", color="#dd8452")

        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.set_ylabel("Score")
        ax.set_ylim(*ylim)
        ax.legend()

        label_offset = (ylim[1] - ylim[0]) * 0.018
        for bars in (acc_bars, f1_bars):
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + label_offset,
                    f"{height:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                )

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Saved: {save_path}")


def plot_synthetic_kde_comparison(
    x_real,
    x_smote,
    x_ctgan,
    features,
    save_path="figures/synth_kde_comparison.png",
):
    """Save a 2x2 KDE plot grid comparing real, SMOTE, and CTGAN feature distributions."""
    _ensure_parent_dir(save_path)

    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, col in zip(axes.ravel(), features):
            sns.kdeplot(x_real[col], ax=ax, label="Real", linewidth=2)
            sns.kdeplot(x_smote[col], ax=ax, label="SMOTE", linestyle="--")
            sns.kdeplot(x_ctgan[col], ax=ax, label="CTGAN", linestyle=":")
            ax.set_title(f"{col} Distribution")
            ax.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    print(f"Saved: {save_path}")


def plot_correlation_diff_heatmaps(
    corr_smote_diff,
    corr_ctgan_diff,
    save_path="figures/synth_corr_diff.png",
):
    """Save side-by-side absolute correlation difference heatmaps for SMOTE and CTGAN."""
    _ensure_parent_dir(save_path)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.heatmap(corr_smote_diff, ax=axes[0], cmap="Reds", vmin=0, vmax=0.3)
    axes[0].set_title("|Corr_Real - Corr_SMOTE|")

    sns.heatmap(corr_ctgan_diff, ax=axes[1], cmap="Reds", vmin=0, vmax=0.3)
    axes[1].set_title("|Corr_Real - Corr_CTGAN|")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved: {save_path}")
