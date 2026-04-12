"""
Paper figure builder driven by a versioned metric snapshot.

This keeps the paper package reproducible without baking metric values
directly into plotting code.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "figures"
METRICS_PATH = ROOT / "paper_metrics.json"

OUTPUT_DIR.mkdir(exist_ok=True)


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 13,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.figsize": (8, 5),
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def load_metrics() -> dict:
    with METRICS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_figure(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUTPUT_DIR / f"{stem}.png")
    fig.savefig(OUTPUT_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"Generated: {stem}")


def fig1_tweeteval_benchmark(metrics: dict) -> None:
    data = metrics["tweet_eval"]
    models = data["models"]
    labels = [m["name"] for m in models]
    accuracy = [m["accuracy"] for m in models]
    f1_macro = [m["f1_macro"] for m in models]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))

    bars1 = ax.bar(
        x - width / 2,
        accuracy,
        width,
        label="Accuracy (%)",
        color="#2E86AB",
        edgecolor="black",
        linewidth=0.5,
    )
    bars2 = ax.bar(
        x + width / 2,
        f1_macro,
        width,
        label="F1-Macro (%)",
        color="#A23B72",
        edgecolor="black",
        linewidth=0.5,
    )

    ax.set_ylabel("Score (%)")
    ax.set_xlabel("Model")
    ax.set_title(f"TweetEval Sentiment Benchmark (n={data['n_samples']:,})", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 85)
    ax.legend(loc="upper left")

    for bar in list(bars1) + list(bars2):
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )


    save_figure(fig, "fig1_tweeteval_benchmark")


def fig2_unimodal_baselines(metrics: dict) -> None:
    data = metrics["multimodal"]["unimodal"]
    labels = [m["name"] for m in data]
    accuracy = [m["accuracy"] for m in data]
    f1_macro = [m["f1_macro"] for m in data]
    colors = ["#2E86AB", "#F18F01", "#C73E1D"]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))

    bars1 = ax.bar(
        x - width / 2,
        accuracy,
        width,
        label="Accuracy (%)",
        color=colors,
        edgecolor="black",
        linewidth=0.5,
        alpha=0.9,
    )
    bars2 = ax.bar(
        x + width / 2,
        f1_macro,
        width,
        label="F1-Macro (%)",
        color=colors,
        edgecolor="black",
        linewidth=0.5,
        alpha=0.5,
        hatch="///",
    )

    ax.set_ylabel("Score (%)")
    ax.set_xlabel("Modality")
    ax.set_title(
        f"Unimodal Baseline Performance (n={metrics['multimodal']['n_samples']})",
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 110)
    ax.legend(
        handles=[
            mpatches.Patch(facecolor="gray", edgecolor="black", label="Accuracy"),
            mpatches.Patch(facecolor="gray", edgecolor="black", alpha=0.5, hatch="///", label="F1-Macro"),
        ],
        loc="upper right",
    )

    for bar in list(bars1) + list(bars2):
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    save_figure(fig, "fig2_unimodal_baselines")


def fig3_fusion_comparison(metrics: dict) -> None:
    data = metrics["multimodal"]["fusion_comparison"]
    labels = [m["name"] for m in data]
    accuracy = [m["accuracy"] for m in data]
    baseline = accuracy[0]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#2E86AB", "#48A9A6", "#C73E1D", "#48A9A6", "#F18F01", "#2E86AB"]
    bars = ax.bar(range(len(labels)), accuracy, color=colors, edgecolor="black", linewidth=0.5)

    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Fusion Configuration")
    ax.set_title(
        f"Multimodal Fusion Strategy Comparison (n={metrics['multimodal']['n_samples']})",
        fontweight="bold",
    )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(85, 102)
    ax.axhline(y=baseline, color="#2E86AB", linestyle="--", alpha=0.5, linewidth=1.5, label="Text-only baseline")
    ax.legend(loc="lower right")

    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
        if i > 0:
            delta = height - baseline
            if abs(delta) > 0.1:
                ax.annotate(
                    f"{delta:+.1f}pp",
                    xy=(bar.get_x() + bar.get_width() / 2, height - 2),
                    ha="center",
                    va="top",
                    fontsize=8,
                    color="red" if delta < 0 else "green",
                )

    save_figure(fig, "fig3_fusion_comparison")


def fig4_normalization_tradeoff(metrics: dict) -> None:
    norm = metrics["normalization"]
    left = norm["tweet_eval"]
    right = norm["profanity_context"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    methods = ["Without\nNormalization", "With\nNormalization"]

    left_scores = [left["without"], left["with"]]
    bars1 = ax1.bar(methods, left_scores, color=["#2E86AB", "#A23B72"], edgecolor="black", linewidth=0.5, width=0.6)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title(f"{left['label']}\n(n={left['n_samples']:,})", fontweight="bold")
    ax1.set_ylim(68, 75)

    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax1.annotate(f"{left['with'] - left['without']:+.1f}pp", xy=(0.5, 71.9), ha="center", fontsize=10, color="red", fontweight="bold")

    right_scores = [right["without"], right["with"]]
    bars2 = ax2.bar(methods, right_scores, color=["#2E86AB", "#48A9A6"], edgecolor="black", linewidth=0.5, width=0.6)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title(f"{right['label']}\n(n={right['n_samples']})", fontweight="bold")
    ax2.set_ylim(82, 98)

    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    ax2.annotate(f"{right['with'] - right['without']:+.1f}pp", xy=(0.5, 90.5), ha="center", fontsize=10, color="green", fontweight="bold")

    save_figure(fig, "fig4_normalization_tradeoff")


def fig5_audio_reliability(metrics: dict) -> None:
    data = metrics["audio_reliability"]
    labels = [m["name"] for m in data]
    entropy = [m["entropy"] for m in data]
    reliability = [m["reliability"] for m in data]
    entropy_colors = ["#F18F01" if m["source"] == "tts" else "#2E86AB" for m in data]
    reliability_colors = ["#C73E1D" if m["source"] == "tts" else "#48A9A6" for m in data]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(x - width / 2, entropy, width, label="Entropy", color=entropy_colors, edgecolor="black", linewidth=0.5, alpha=0.8)
    ax.bar(x + width / 2, reliability, width, label="Reliability Score", color=reliability_colors, edgecolor="black", linewidth=0.5, alpha=0.8)

    ax.set_ylabel("Score (0-1)")
    ax.set_xlabel("Audio Sample")
    ax.set_title("Audio Modality Reliability Detection", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.15)
    ax.axhline(y=0.70, color="red", linestyle="--", alpha=0.7, linewidth=1.5, label="Filter threshold (0.70)")
    ax.legend(loc="upper left")

    save_figure(fig, "fig5_audio_reliability")


def fig6_architecture(metrics: dict) -> None:
    weights = metrics["multimodal"]["default_weights"]
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.8, 8)
    ax.axis("off")

    colors = {
        "text": "#2E86AB",
        "image": "#48A9A6",
        "audio": "#F18F01",
        "fusion": "#A23B72",
    }

    def draw_box(x: float, y: float, w: float, h: float, color: str, text: str, fontsize: int = 9) -> None:
        box = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.2",
            facecolor=color,
            edgecolor="black",
            linewidth=1.5,
            alpha=0.85,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", wrap=True)

    draw_box(0.5, 6.5, 2, 1, "#E8E8E8", "Text Input", 10)
    draw_box(5.0, 6.5, 2, 1, "#E8E8E8", "Image Input", 10)
    draw_box(9.5, 6.5, 2, 1, "#E8E8E8", "Audio Input", 10)

    draw_box(0.0, 4.5, 3, 1.5, colors["text"], "Normalizer\n+ RoBERTa", 10)
    draw_box(4.5, 4.5, 3, 1.5, colors["image"], "BLIP Caption\n+ RoBERTa", 10)
    draw_box(9.0, 4.5, 3, 1.5, colors["audio"], "HuBERT\n+ Reliability", 10)

    draw_box(0.25, 2.8, 2.5, 0.8, colors["text"], "Conf: 0.95", 9)
    draw_box(4.75, 2.8, 2.5, 0.8, colors["image"], "Conf: 0.72", 9)
    draw_box(9.25, 2.8, 2.5, 0.8, colors["audio"], "Conf: 0.45", 9)

    draw_box(
        4.0,
        1.0,
        4.0,
        1.2,
        colors["fusion"],
        f"Late Fusion\n(Weight: {weights['text']:.1f} / {weights['image']:.1f} / 0.0)",
        10,
    )
    draw_box(4.5, -0.5, 3, 0.9, "#2E86AB", "Final: Positive (92%)", 10)

    arrow_style = dict(arrowstyle="->", color="gray", lw=1.5)
    ax.annotate("", xy=(1.5, 6), xytext=(1.5, 6.5), arrowprops=arrow_style)
    ax.annotate("", xy=(6, 6), xytext=(6, 6.5), arrowprops=arrow_style)
    ax.annotate("", xy=(10.5, 6), xytext=(10.5, 6.5), arrowprops=arrow_style)
    ax.annotate("", xy=(1.5, 3.6), xytext=(1.5, 4.5), arrowprops=arrow_style)
    ax.annotate("", xy=(6, 3.6), xytext=(6, 4.5), arrowprops=arrow_style)
    ax.annotate("", xy=(10.5, 3.6), xytext=(10.5, 4.5), arrowprops=arrow_style)
    ax.annotate("", xy=(4.5, 1.6), xytext=(1.5, 2.8), arrowprops=arrow_style)
    ax.annotate("", xy=(6, 2.2), xytext=(6, 2.8), arrowprops=arrow_style)
    ax.annotate("", xy=(7.5, 1.6), xytext=(10.5, 2.8), arrowprops=dict(arrowstyle="->", color="red", lw=1.5, linestyle="--"))
    ax.annotate("", xy=(6, 0.4), xytext=(6, 1), arrowprops=arrow_style)
    ax.text(10.5, 2.3, f"Filtered\n(< {weights['threshold']:.1f})", ha="center", fontsize=8, color="red")
    ax.set_title("System Architecture: Confidence-Filtered Late Fusion", fontsize=14, fontweight="bold", pad=20)

    save_figure(fig, "fig6_architecture")


def fig7_confusion_matrix(metrics: dict) -> None:
    """Confusion matrix for RoBERTa on TweetEval, read from paper_metrics.json."""
    data = metrics["tweet_eval"]
    confusion = np.array(data["confusion_matrix"])
    labels = [l.capitalize() for l in data["confusion_labels"]]

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(confusion, cmap="Blues")

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(
        f"Confusion Matrix: RoBERTa on TweetEval (n={data['n_samples']:,})",
        fontweight="bold",
    )

    for i in range(len(labels)):
        for j in range(len(labels)):
            value = confusion[i, j]
            color = "white" if value > confusion.max() * 0.5 else "black"
            ax.text(
                j, i, f"{value}",
                ha="center", va="center",
                fontsize=12, color=color, fontweight="bold",
            )

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Count", fontsize=10)

    save_figure(fig, "fig7_confusion_matrix")

def main() -> None:
    metrics = load_metrics()
    print("=" * 60)
    print("Generating Publication Figures")
    print("=" * 60)

    fig1_tweeteval_benchmark(metrics)
    fig2_unimodal_baselines(metrics)
    fig3_fusion_comparison(metrics)
    fig4_normalization_tradeoff(metrics)
    fig5_audio_reliability(metrics)
    fig6_architecture(metrics)

    fig7_confusion_matrix(metrics)

    print("=" * 60)
    print(f"All figures saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
