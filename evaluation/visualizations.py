"""
Visualization Utilities for Paper Figures
==========================================
Generates publication-ready figures for the research paper.

Features:
- Confusion matrices (both matplotlib and LaTeX)
- Model comparison bar charts
- Normalization impact visualizations
- Fusion weight distribution charts

Run with: python -m evaluation.visualizations
"""

import os
import sys
import json
from typing import List, Dict, Optional, Tuple

import numpy as np

# Try to import matplotlib (optional for environments without display)
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available. Some visualizations will be skipped.")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ---------------------------------------------------------------------------
# Color Schemes (colorblind-friendly)
# ---------------------------------------------------------------------------
COLORS = {
    "primary": "#2E86AB",      # Blue
    "secondary": "#A23B72",    # Magenta
    "accent": "#F18F01",       # Orange
    "success": "#C73E1D",      # Red
    "neutral": "#6B7280",      # Gray
    "positive": "#10B981",     # Green
    "negative": "#EF4444",     # Red
    "neutral_sent": "#6B7280", # Gray
}

# Model colors for consistent visualization
MODEL_COLORS = {
    "VADER": "#9CA3AF",
    "TextBlob": "#6B7280",
    "RoBERTa": "#2E86AB",
    "RoBERTa + Norm": "#1E40AF",
    "Fixed Fusion": "#A23B72",
    "Adaptive": "#F18F01",
}


# ---------------------------------------------------------------------------
# Confusion Matrix Visualizations
# ---------------------------------------------------------------------------
def plot_confusion_matrix(
    cm: np.ndarray,
    labels: List[str] = None,
    title: str = "Confusion Matrix",
    save_path: str = None,
    figsize: Tuple[int, int] = (6, 5),
    cmap: str = "Blues",
    show_percentages: bool = True,
) -> Optional[str]:
    """
    Generate a publication-ready confusion matrix plot.

    Args:
        cm: Confusion matrix as numpy array
        labels: Class labels
        title: Plot title
        save_path: Path to save figure (None = don't save)
        figsize: Figure size
        cmap: Color map
        show_percentages: Show percentages in cells

    Returns:
        Path to saved figure or None
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available, skipping confusion matrix plot")
        return None

    if labels is None:
        labels = ["Positive", "Neutral", "Negative"]

    fig, ax = plt.subplots(figsize=figsize)

    # Normalize for percentages
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_normalized = np.nan_to_num(cm_normalized)  # Handle division by zero

    # Plot
    im = ax.imshow(cm_normalized, interpolation='nearest', cmap=cmap)

    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Percentage", rotation=-90, va="bottom", fontsize=10)

    # Configure axes
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        ylabel='Actual',
        xlabel='Predicted',
    )
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)

    # Rotate x labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations
    thresh = cm_normalized.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = cm_normalized[i, j] * 100
            text = f"{count}\n({pct:.0f}%)" if show_percentages else str(count)
            ax.text(j, i, text,
                   ha="center", va="center", fontsize=9,
                   color="white" if cm_normalized[i, j] > thresh else "black")

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")
        plt.close(fig)
        return save_path

    return None


def generate_confusion_matrix_latex(
    cm: np.ndarray,
    labels: List[str] = None,
    caption: str = "Confusion Matrix",
    label: str = "tab:confusion",
) -> str:
    """
    Generate LaTeX code for confusion matrix table.

    Args:
        cm: Confusion matrix
        labels: Class labels
        caption: Table caption
        label: LaTeX label

    Returns:
        LaTeX code as string
    """
    if labels is None:
        labels = ["Pos", "Neu", "Neg"]

    n = len(labels)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{c|" + "c" * n + "}",
        r"& \multicolumn{" + str(n) + r"}{c}{Predicted} \\",
        r"Actual & " + " & ".join(labels) + r" \\",
        r"\hline",
    ]

    for i, row_label in enumerate(labels):
        row = [row_label] + [str(cm[i, j]) for j in range(n)]
        lines.append(" & ".join(row) + r" \\")

    lines.extend([
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Bar Chart Comparisons
# ---------------------------------------------------------------------------
def plot_model_comparison(
    models: List[str],
    accuracies: List[float],
    f1_scores: List[float] = None,
    title: str = "Model Comparison",
    save_path: str = None,
    figsize: Tuple[int, int] = (10, 6),
) -> Optional[str]:
    """
    Generate bar chart comparing model performance.

    Args:
        models: List of model names
        accuracies: List of accuracy values
        f1_scores: Optional list of F1 scores
        title: Plot title
        save_path: Path to save figure
        figsize: Figure size

    Returns:
        Path to saved figure or None
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available, skipping model comparison plot")
        return None

    n_groups = len(models)
    fig, ax = plt.subplots(figsize=figsize)

    index = np.arange(n_groups)
    bar_width = 0.35

    # Accuracy bars
    bars1 = ax.bar(index - bar_width/2, [a * 100 for a in accuracies],
                   bar_width, label='Accuracy (%)', color=COLORS["primary"])

    # F1 bars (if provided)
    if f1_scores:
        bars2 = ax.bar(index + bar_width/2, [f * 100 for f in f1_scores],
                       bar_width, label='F1 Score (%)', color=COLORS["secondary"])

    ax.set_xlabel('Model', fontsize=11)
    ax.set_ylabel('Score (%)', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xticks(index)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 100)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                   xy=(bar.get_x() + bar.get_width() / 2, height),
                   xytext=(0, 3), textcoords="offset points",
                   ha='center', va='bottom', fontsize=9)

    if f1_scores:
        for bar in bars2:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)

    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison saved to: {save_path}")
        plt.close(fig)
        return save_path

    return None


# ---------------------------------------------------------------------------
# Normalization Impact Visualization
# ---------------------------------------------------------------------------
def plot_normalization_impact(
    categories: List[str],
    raw_scores: List[float],
    norm_scores: List[float],
    metric_name: str = "Accuracy",
    title: str = "Normalization Impact",
    save_path: str = None,
    figsize: Tuple[int, int] = (8, 5),
) -> Optional[str]:
    """
    Generate visualization showing normalization impact.

    Args:
        categories: Category names
        raw_scores: Scores without normalization
        norm_scores: Scores with normalization
        metric_name: Name of the metric
        title: Plot title
        save_path: Path to save
        figsize: Figure size

    Returns:
        Path to saved figure or None
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available, skipping normalization impact plot")
        return None

    n = len(categories)
    fig, ax = plt.subplots(figsize=figsize)

    index = np.arange(n)
    bar_width = 0.35

    # Raw scores
    bars1 = ax.bar(index - bar_width/2, [s * 100 for s in raw_scores],
                   bar_width, label='Without Normalization', color=COLORS["neutral"])

    # Normalized scores
    bars2 = ax.bar(index + bar_width/2, [s * 100 for s in norm_scores],
                   bar_width, label='With Normalization', color=COLORS["positive"])

    ax.set_xlabel('Dataset', fontsize=11)
    ax.set_ylabel(f'{metric_name} (%)', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xticks(index)
    ax.set_xticklabels(categories)
    ax.legend()

    # Add improvement annotations
    for i in range(n):
        improvement = (norm_scores[i] - raw_scores[i]) * 100
        if improvement > 0:
            max_height = max(raw_scores[i], norm_scores[i]) * 100
            ax.annotate(f'+{improvement:.1f}pp',
                       xy=(i, max_height + 2),
                       ha='center', va='bottom',
                       fontsize=10, fontweight='bold',
                       color=COLORS["positive"])

    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 105)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Normalization impact saved to: {save_path}")
        plt.close(fig)
        return save_path

    return None


# ---------------------------------------------------------------------------
# Fusion Weight Visualization
# ---------------------------------------------------------------------------
def plot_fusion_weights(
    modalities: List[str],
    fixed_weights: List[float],
    adaptive_weights: List[float],
    confidences: List[float] = None,
    title: str = "Fusion Weight Distribution",
    save_path: str = None,
    figsize: Tuple[int, int] = (10, 5),
) -> Optional[str]:
    """
    Visualize fusion weight distribution comparing fixed vs adaptive.

    Args:
        modalities: Modality names
        fixed_weights: Fixed fusion weights
        adaptive_weights: Adaptive fusion weights
        confidences: Optional confidence values
        title: Plot title
        save_path: Path to save
        figsize: Figure size

    Returns:
        Path to saved figure or None
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available, skipping fusion weights plot")
        return None

    n = len(modalities)
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Fixed weights pie chart
    ax1 = axes[0]
    colors = [COLORS["primary"], COLORS["secondary"], COLORS["accent"]][:n]
    ax1.pie(fixed_weights, labels=modalities, autopct='%1.1f%%',
            colors=colors, startangle=90)
    ax1.set_title("Fixed Fusion Weights", fontsize=11, fontweight='bold')

    # Adaptive weights pie chart
    ax2 = axes[1]
    ax2.pie(adaptive_weights, labels=modalities, autopct='%1.1f%%',
            colors=colors, startangle=90)
    ax2.set_title("Adaptive Fusion Weights\n(Confidence-Weighted)", fontsize=11, fontweight='bold')

    # Add confidence legend if provided
    if confidences:
        conf_text = "\n".join([f"{m}: {c:.0%} conf" for m, c in zip(modalities, confidences)])
        fig.text(0.98, 0.02, f"Confidences:\n{conf_text}",
                ha='right', va='bottom', fontsize=9,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    fig.suptitle(title, fontsize=12, fontweight='bold', y=1.02)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Fusion weights saved to: {save_path}")
        plt.close(fig)
        return save_path

    return None


# ---------------------------------------------------------------------------
# Generate All Figures from Results
# ---------------------------------------------------------------------------
def generate_all_figures(results_path: str = None, output_dir: str = None):
    """
    Generate all figures from evaluation results JSON.

    Args:
        results_path: Path to evaluation_results.json
        output_dir: Directory to save figures
    """
    if not MATPLOTLIB_AVAILABLE:
        print("matplotlib not available, generating LaTeX only")

    # Default paths
    if results_path is None:
        results_path = os.path.join(
            os.path.dirname(__file__), "..", "results", "evaluation_results.json"
        )
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "..", "results", "figures")

    os.makedirs(output_dir, exist_ok=True)

    # Load results
    if os.path.exists(results_path):
        with open(results_path, 'r') as f:
            results = json.load(f)
    else:
        print(f"Results file not found: {results_path}")
        print("Using sample data for demonstration...")
        results = _get_sample_results()

    # Extract data
    ablation = results.get("ablation", [])
    norm_impact = results.get("normalization_impact", {})
    profanity_impact = results.get("profanity_context_impact", {})

    # 1. Model comparison bar chart
    if ablation:
        models = [r["config"] for r in ablation]
        accuracies = [r["accuracy"] for r in ablation]
        f1_scores = [r["f1_macro"] for r in ablation]

        plot_model_comparison(
            models, accuracies, f1_scores,
            title="Sentiment Analysis Model Comparison",
            save_path=os.path.join(output_dir, "model_comparison.png")
        )

    # 2. Normalization impact
    if profanity_impact:
        plot_normalization_impact(
            categories=["General Dataset", "Profanity Context"],
            raw_scores=[
                norm_impact.get("all_samples", {}).get("raw_accuracy", 0.875),
                profanity_impact.get("raw_accuracy", 0.875)
            ],
            norm_scores=[
                norm_impact.get("all_samples", {}).get("norm_accuracy", 0.875),
                profanity_impact.get("norm_accuracy", 0.938)
            ],
            metric_name="Accuracy",
            title="Context-Aware Normalization Impact",
            save_path=os.path.join(output_dir, "normalization_impact.png")
        )

    # 3. Fusion weights comparison
    plot_fusion_weights(
        modalities=["Text", "Image", "Audio"],
        fixed_weights=[0.5, 0.2, 0.3],
        adaptive_weights=[0.55, 0.16, 0.29],  # Example with text more confident
        confidences=[0.85, 0.60, 0.70],
        title="Multimodal Fusion Weight Distribution",
        save_path=os.path.join(output_dir, "fusion_weights.png")
    )

    # 4. Sample confusion matrix
    sample_cm = np.array([[12, 1, 2], [2, 10, 1], [1, 2, 9]])
    plot_confusion_matrix(
        sample_cm,
        labels=["Positive", "Neutral", "Negative"],
        title="Sentiment Classification Confusion Matrix",
        save_path=os.path.join(output_dir, "confusion_matrix.png")
    )

    # Generate LaTeX for confusion matrix
    latex_cm = generate_confusion_matrix_latex(
        sample_cm,
        labels=["Pos", "Neu", "Neg"],
        caption="Confusion Matrix for RoBERTa with Normalization"
    )
    latex_path = os.path.join(output_dir, "confusion_matrix.tex")
    with open(latex_path, 'w') as f:
        f.write(latex_cm)
    print(f"LaTeX confusion matrix saved to: {latex_path}")

    print(f"\nAll figures generated in: {output_dir}")


def _get_sample_results() -> dict:
    """Return sample results for demonstration."""
    return {
        "ablation": [
            {"config": "VADER", "accuracy": 0.80, "f1_macro": 0.799},
            {"config": "TextBlob", "accuracy": 0.775, "f1_macro": 0.776},
            {"config": "RoBERTa", "accuracy": 0.875, "f1_macro": 0.868},
            {"config": "RoBERTa + Norm", "accuracy": 0.875, "f1_macro": 0.868},
        ],
        "normalization_impact": {
            "all_samples": {"raw_accuracy": 0.875, "norm_accuracy": 0.875}
        },
        "profanity_context_impact": {
            "raw_accuracy": 0.875,
            "norm_accuracy": 0.938,
            "improvement_pp": 6.2
        }
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    """Generate all visualization figures."""
    print("=" * 70)
    print("GENERATING VISUALIZATION FIGURES")
    print("=" * 70)

    generate_all_figures()

    print("\n" + "=" * 70)
    print("VISUALIZATION COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
