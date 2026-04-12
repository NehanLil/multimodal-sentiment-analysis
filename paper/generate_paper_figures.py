from paper_figure_builder import main as _paper_figure_main

if __name__ == "__main__":
    _paper_figure_main()
    raise SystemExit

"""
Legacy entry point retained for compatibility.

The maintained implementation lives in `paper_figure_builder.py` and reads
from the versioned `paper_metrics.json` snapshot.
"""

import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os
import sys
from pathlib import Path

# Set publication style
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.figsize': (8, 5),
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Paths
SCRIPT_DIR = Path(__file__).parent
OUTPUT_DIR = SCRIPT_DIR / 'figures'
RESULTS_DIR = SCRIPT_DIR.parent / 'results'
OUTPUT_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Data Loading Utilities
# ---------------------------------------------------------------------------
def load_json(filename: str) -> dict:
    """Load a JSON result file, returning empty dict if not found."""
    path = RESULTS_DIR / filename
    if path.exists():
        with open(path) as f:
            return json.load(f)
    print(f"  [WARNING] Result file not found: {path}")
    return {}


def get_ablation_result(results: list, config_name: str) -> dict:
    """Find a specific config in ablation results."""
    for r in results:
        if r.get("config") == config_name:
            return r
    return {}


# ---------------------------------------------------------------------------
# Figure 1: TweetEval Benchmark
# ---------------------------------------------------------------------------
def fig1_tweeteval_benchmark():
    """
    Figure 1: TweetEval Benchmark Results - Model Comparison

    DATA SOURCE: results/tweeteval_benchmark.json (if exists)
    FALLBACK: Placeholder values marked clearly
    """
    # Try to load TweetEval results
    tweeteval = load_json("tweeteval_benchmark.json")

    if tweeteval and "results" in tweeteval:
        # Use measured data
        results = tweeteval["results"]
        models = []
        accuracy = []
        f1_macro = []
        for r in results:
            models.append(r["model"].replace("RoBERTa", "RoBERTa\n"))
            accuracy.append(r["accuracy"] * 100)
            f1_macro.append(r["f1_macro"])
        data_source = "MEASURED"
        n_samples = tweeteval.get("n_samples", "?")
    else:
        # PLACEHOLDER: These values need actual TweetEval evaluation
        print("  [PLACEHOLDER] Using target values - run TweetEval evaluation to get real data")
        models = ['VADER', 'TextBlob', 'RoBERTa\n(Ours)', 'RoBERTa\n+ Norm']
        accuracy = [62.0, 58.0, 72.2, 71.6]  # PLACEHOLDER - need actual evaluation
        f1_macro = [0.58, 0.54, 0.724, 0.715]  # PLACEHOLDER
        data_source = "PLACEHOLDER"
        n_samples = 12284

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    bars1 = ax.bar(x - width/2, accuracy, width, label='Accuracy (%)',
                   color='#2E86AB', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, [f*100 for f in f1_macro], width, label='F1-Macro (%)',
                   color='#A23B72', edgecolor='black', linewidth=0.5)

    ax.set_ylabel('Score (%)')
    ax.set_xlabel('Model')
    title = f'TweetEval Sentiment Benchmark (n={n_samples})'
    if data_source == "PLACEHOLDER":
        title += ' [PLACEHOLDER DATA]'
    ax.set_title(title, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend(loc='upper left')
    ax.set_ylim(0, 85)

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    ax.axhline(y=max(accuracy), color='#2E86AB', linestyle='--', alpha=0.3, linewidth=1)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig1_tweeteval_benchmark.png')
    plt.savefig(OUTPUT_DIR / 'fig1_tweeteval_benchmark.pdf')
    plt.close()
    print(f"Generated: fig1_tweeteval_benchmark [{data_source}]")


# ---------------------------------------------------------------------------
# Figure 2: Unimodal Baselines
# ---------------------------------------------------------------------------
def fig2_unimodal_baselines():
    """
    Figure 2: Unimodal Baseline Comparison

    DATA SOURCE: results/unimodal_baselines.json (if exists)
    FALLBACK: Placeholder values
    """
    unimodal = load_json("unimodal_baselines.json")

    if unimodal and "results" in unimodal:
        results = unimodal["results"]
        modalities = [r["modality"] for r in results]
        accuracy = [r["accuracy"] * 100 for r in results]
        f1_macro = [r["f1_macro"] * 100 for r in results]
        n_samples = unimodal.get("n_samples", "?")
        data_source = "MEASURED"
    else:
        # PLACEHOLDER: These need actual multimodal evaluation
        print("  [PLACEHOLDER] Using target values - run unimodal evaluation to get real data")
        modalities = ['Text Only', 'Audio Only', 'Image Only']
        accuracy = [97.7, 65.1, 53.5]  # PLACEHOLDER
        f1_macro = [97.8, 59.3, 44.1]  # PLACEHOLDER
        n_samples = 43
        data_source = "PLACEHOLDER"

    colors = ['#2E86AB', '#F18F01', '#C73E1D']

    fig, ax = plt.subplots(figsize=(7, 5))

    x = np.arange(len(modalities))
    width = 0.35

    bars1 = ax.bar(x - width/2, accuracy, width, label='Accuracy (%)',
                   color=colors, edgecolor='black', linewidth=0.5, alpha=0.9)
    bars2 = ax.bar(x + width/2, f1_macro, width, label='F1-Macro (%)',
                   color=colors, edgecolor='black', linewidth=0.5, alpha=0.5,
                   hatch='///')

    ax.set_ylabel('Score (%)')
    ax.set_xlabel('Modality')
    title = f'Unimodal Baseline Performance (n={n_samples})'
    if data_source == "PLACEHOLDER":
        title += ' [PLACEHOLDER DATA]'
    ax.set_title(title, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(modalities)
    ax.set_ylim(0, 110)

    # Custom legend
    legend_elements = [
        mpatches.Patch(facecolor='gray', edgecolor='black', label='Accuracy'),
        mpatches.Patch(facecolor='gray', edgecolor='black', alpha=0.5, hatch='///', label='F1-Macro')
    ]
    ax.legend(handles=legend_elements, loc='upper right')

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Add gap annotations
    if len(accuracy) >= 2:
        ax.annotate('', xy=(0, accuracy[0]), xytext=(1, accuracy[1]),
                    arrowprops=dict(arrowstyle='<->', color='gray', lw=1.5))
        ax.text(0.5, (accuracy[0] + accuracy[1])/2, f'{accuracy[1]-accuracy[0]:+.1f}pp',
                ha='center', fontsize=9, color='gray')

    if len(accuracy) >= 3:
        ax.annotate('', xy=(1, accuracy[1]), xytext=(2, accuracy[2]),
                    arrowprops=dict(arrowstyle='<->', color='gray', lw=1.5))
        ax.text(1.5, (accuracy[1] + accuracy[2])/2, f'{accuracy[2]-accuracy[1]:+.1f}pp',
                ha='center', fontsize=9, color='gray')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig2_unimodal_baselines.png')
    plt.savefig(OUTPUT_DIR / 'fig2_unimodal_baselines.pdf')
    plt.close()
    print(f"Generated: fig2_unimodal_baselines [{data_source}]")


# ---------------------------------------------------------------------------
# Figure 3: Fusion Strategy Comparison
# ---------------------------------------------------------------------------
def fig3_fusion_comparison():
    """
    Figure 3: Fusion Strategy Comparison

    DATA SOURCE: results/ablation_results.json
    NOTE: Current ablation uses text-only simulation for fusion strategies
    """
    ablation = load_json("ablation_results.json")

    if ablation and "results" in ablation:
        results = ablation["results"]

        # Extract text baseline
        text_raw = get_ablation_result(results, "Text (Raw)")
        text_baseline_acc = text_raw.get("accuracy", 0.875) * 100

        # Map config names to display names
        config_mapping = {
            "Text (Raw)": "Text Only\n(Baseline)",
            "Fixed Fusion": "Fixed Fusion",
            "Adaptive (conf)": "Adaptive\n(confidence)",
            "Adaptive (entropy)": "Adaptive\n(entropy)",
        }

        configs = []
        accuracy = []
        for r in results:
            cfg = r.get("config", "")
            if cfg in config_mapping:
                configs.append(config_mapping[cfg])
                accuracy.append(r["accuracy"] * 100)

        n_samples = ablation.get("metadata", {}).get("n_samples", 40)
        data_source = "MEASURED (text-only simulation)"
    else:
        # PLACEHOLDER fallback
        print("  [PLACEHOLDER] Using target values")
        configs = [
            'Text Only\n(Baseline)',
            'T+I Fixed\n(0.7/0.3)',
            'T+I Adaptive\n(0.7/0.3)',
            'T+I Adaptive\n(0.8/0.2)',
            'Trimodal\n(No Filter)',
            'Trimodal\n(Filter 0.7)'
        ]
        accuracy = [97.7, 97.7, 95.3, 97.7, 90.7, 97.7]
        text_baseline_acc = 97.7
        n_samples = 43
        data_source = "PLACEHOLDER"

    fig, ax = plt.subplots(figsize=(10, 5))

    colors = ['#2E86AB' if acc >= text_baseline_acc - 0.1 else '#C73E1D' for acc in accuracy]

    bars = ax.bar(range(len(configs)), accuracy, color=colors,
                  edgecolor='black', linewidth=0.5)

    ax.set_ylabel('Accuracy (%)')
    ax.set_xlabel('Fusion Configuration')
    title = f'Fusion Strategy Comparison (n={n_samples})'
    if "PLACEHOLDER" in data_source:
        title += ' [PLACEHOLDER DATA]'
    elif "simulation" in data_source:
        title += '\n[NOTE: Text-only simulation - fusion results may equal baseline]'
    ax.set_title(title, fontweight='bold', fontsize=11)
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs, fontsize=9)
    ax.set_ylim(min(accuracy) - 5, max(accuracy) + 5)

    # Add baseline reference line
    ax.axhline(y=text_baseline_acc, color='#2E86AB', linestyle='--', alpha=0.5, linewidth=1.5,
               label='Text-only baseline')

    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

        # Add delta annotations for non-baseline
        if i > 0:
            delta = height - text_baseline_acc
            if abs(delta) > 0.1:
                delta_text = f'{delta:+.1f}pp'
                ax.annotate(delta_text,
                           xy=(bar.get_x() + bar.get_width() / 2, height - 2),
                           ha='center', va='top', fontsize=8,
                           color='red' if delta < 0 else 'green')

    ax.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig3_fusion_comparison.png')
    plt.savefig(OUTPUT_DIR / 'fig3_fusion_comparison.pdf')
    plt.close()
    print(f"Generated: fig3_fusion_comparison [{data_source}]")


# ---------------------------------------------------------------------------
# Figure 4: Normalization Trade-off
# ---------------------------------------------------------------------------
def fig4_normalization_tradeoff():
    """
    Figure 4: Normalization Impact Trade-off

    DATA SOURCE: results/evaluation_results.json (profanity_context_impact)
    """
    eval_results = load_json("evaluation_results.json")

    # TweetEval data (still needs actual benchmark run)
    tweeteval = load_json("tweeteval_benchmark.json")
    if tweeteval and "normalization_comparison" in tweeteval:
        norm_data = tweeteval["normalization_comparison"]
        tweeteval_raw = norm_data["raw_accuracy"] * 100
        tweeteval_norm = norm_data["norm_accuracy"] * 100
        tweeteval_n = tweeteval.get("n_samples", 12284)
        tweeteval_source = "MEASURED"
    else:
        # PLACEHOLDER for TweetEval
        tweeteval_raw = 72.2
        tweeteval_norm = 71.6
        tweeteval_n = 12284
        tweeteval_source = "PLACEHOLDER"

    # Profanity context data from actual evaluation
    if eval_results and "profanity_context_impact" in eval_results:
        prof_data = eval_results["profanity_context_impact"]
        profanity_raw = prof_data["raw_accuracy"] * 100
        profanity_norm = prof_data["norm_accuracy"] * 100
        profanity_n = prof_data["n_samples"]
        profanity_source = "MEASURED"
    else:
        # PLACEHOLDER
        profanity_raw = 87.5
        profanity_norm = 93.8
        profanity_n = 16
        profanity_source = "PLACEHOLDER"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

    # Left: TweetEval (general tweets)
    methods = ['Without\nNormalization', 'With\nNormalization']

    bars1 = ax1.bar(methods, [tweeteval_raw, tweeteval_norm],
                    color=['#2E86AB', '#A23B72'],
                    edgecolor='black', linewidth=0.5, width=0.6)
    ax1.set_ylabel('Accuracy (%)')
    title1 = f'TweetEval Benchmark\n(n={tweeteval_n:,} general tweets)'
    if tweeteval_source == "PLACEHOLDER":
        title1 += '\n[PLACEHOLDER]'
    ax1.set_title(title1, fontweight='bold')
    ax1.set_ylim(min(tweeteval_raw, tweeteval_norm) - 4, max(tweeteval_raw, tweeteval_norm) + 3)

    for bar in bars1:
        height = bar.get_height()
        ax1.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Add delta
    delta1 = tweeteval_norm - tweeteval_raw
    color1 = 'green' if delta1 > 0 else 'red'
    ax1.annotate(f'{delta1:+.1f}pp', xy=(0.5, (tweeteval_raw + tweeteval_norm)/2),
                 ha='center', fontsize=10, color=color1, fontweight='bold')

    # Right: Profanity context
    bars2 = ax2.bar(methods, [profanity_raw, profanity_norm],
                    color=['#2E86AB', '#48A9A6'],
                    edgecolor='black', linewidth=0.5, width=0.6)
    ax2.set_ylabel('Accuracy (%)')
    title2 = f'Profanity Context Dataset\n(n={profanity_n} context-dependent samples)'
    if profanity_source == "PLACEHOLDER":
        title2 += '\n[PLACEHOLDER]'
    ax2.set_title(title2, fontweight='bold')
    ax2.set_ylim(min(profanity_raw, profanity_norm) - 6, max(profanity_raw, profanity_norm) + 4)

    for bar in bars2:
        height = bar.get_height()
        ax2.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Add delta
    delta2 = profanity_norm - profanity_raw
    color2 = 'green' if delta2 > 0 else 'red'
    ax2.annotate(f'{delta2:+.1f}pp', xy=(0.5, (profanity_raw + profanity_norm)/2),
                 ha='center', fontsize=10, color=color2, fontweight='bold')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig4_normalization_tradeoff.png')
    plt.savefig(OUTPUT_DIR / 'fig4_normalization_tradeoff.pdf')
    plt.close()
    print(f"Generated: fig4_normalization_tradeoff [TweetEval: {tweeteval_source}, Profanity: {profanity_source}]")


# ---------------------------------------------------------------------------
# Figure 5: Audio Reliability Detection
# ---------------------------------------------------------------------------
def fig5_audio_reliability():
    """
    Figure 5: Audio Reliability Detection

    DATA SOURCE: results/audio_reliability.json (if exists)
    NOTE: Reliability formula in code differs from paper - see audio_sentiment.py:291
    """
    audio_data = load_json("audio_reliability.json")

    if audio_data and "samples" in audio_data:
        samples = [s["name"] for s in audio_data["samples"]]
        entropy = [s["entropy"] for s in audio_data["samples"]]
        reliability = [s["reliability"] for s in audio_data["samples"]]
        data_source = "MEASURED"
    else:
        # PLACEHOLDER values
        print("  [PLACEHOLDER] Using example values - run audio reliability evaluation")
        samples = ['TTS\nHappy', 'TTS\nAngry', 'TTS\nSad', 'TTS\nNeutral',
                   'Real\nHappy 1', 'Real\nHappy 2', 'Real\nSad']
        entropy = [0.42, 0.45, 0.48, 0.56, 0.75, 0.78, 0.71]
        reliability = [0.58, 0.62, 0.65, 0.75, 0.98, 1.00, 0.94]
        data_source = "PLACEHOLDER"

    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(samples))
    width = 0.35

    # Color by TTS vs Real (first 4 = TTS if using placeholder)
    n_tts = 4 if data_source == "PLACEHOLDER" else sum(1 for s in samples if 'TTS' in s.upper())
    colors_entropy = ['#F18F01'] * n_tts + ['#2E86AB'] * (len(samples) - n_tts)
    colors_rel = ['#C73E1D'] * n_tts + ['#48A9A6'] * (len(samples) - n_tts)

    bars1 = ax.bar(x - width/2, entropy, width, label='Entropy',
                   color=colors_entropy, edgecolor='black', linewidth=0.5, alpha=0.8)
    bars2 = ax.bar(x + width/2, reliability, width, label='Reliability Score',
                   color=colors_rel, edgecolor='black', linewidth=0.5, alpha=0.8)

    ax.set_ylabel('Score (0-1)')
    ax.set_xlabel('Audio Sample')
    title = 'Audio Modality Reliability Detection'
    if data_source == "PLACEHOLDER":
        title += ' [PLACEHOLDER DATA]'
    ax.set_title(title, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(samples, fontsize=9)
    ax.legend(loc='upper left')
    ax.set_ylim(0, 1.15)

    # Add threshold line
    ax.axhline(y=0.70, color='red', linestyle='--', alpha=0.7, linewidth=1.5,
               label='Filter threshold (0.70)')
    ax.text(len(samples) - 0.5, 0.72, 'Filter threshold', fontsize=9, color='red')

    # Add region labels
    ax.axvspan(-0.5, n_tts - 0.5, alpha=0.1, color='red')
    ax.axvspan(n_tts - 0.5, len(samples) - 0.5, alpha=0.1, color='green')
    ax.text((n_tts-1)/2, 1.08, 'TTS Audio\n(Low Reliability)', ha='center', fontsize=9, color='#C73E1D')
    ax.text((n_tts + len(samples) - 1)/2, 1.08, 'Real Audio\n(High Reliability)', ha='center', fontsize=9, color='#48A9A6')

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig5_audio_reliability.png')
    plt.savefig(OUTPUT_DIR / 'fig5_audio_reliability.pdf')
    plt.close()
    print(f"Generated: fig5_audio_reliability [{data_source}]")


# ---------------------------------------------------------------------------
# Figure 6: Architecture Diagram
# ---------------------------------------------------------------------------
def fig6_architecture():
    """
    Figure 6: System Architecture Diagram

    This is a conceptual diagram, not data-driven.
    NOTE: Example confidence values shown are illustrative.
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.8, 8)
    ax.axis('off')

    # Colors
    TEXT_COLOR = '#2E86AB'
    IMAGE_COLOR = '#48A9A6'
    AUDIO_COLOR = '#F18F01'
    FUSION_COLOR = '#A23B72'

    # Helper function for rounded boxes
    def draw_box(x, y, w, h, color, text, fontsize=9):
        box = mpatches.FancyBboxPatch((x, y), w, h,
                                       boxstyle="round,pad=0.05,rounding_size=0.2",
                                       facecolor=color, edgecolor='black',
                                       linewidth=1.5, alpha=0.85)
        ax.add_patch(box)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', wrap=True)

    # Input layer
    draw_box(0.5, 6.5, 2, 1, '#E8E8E8', 'Text Input', 10)
    draw_box(5, 6.5, 2, 1, '#E8E8E8', 'Image Input', 10)
    draw_box(9.5, 6.5, 2, 1, '#E8E8E8', 'Audio Input', 10)

    # Processing layer
    draw_box(0, 4.5, 3, 1.5, TEXT_COLOR, 'Normalizer\n+ RoBERTa', 10)
    draw_box(4.5, 4.5, 3, 1.5, IMAGE_COLOR, 'BLIP Caption\n+ RoBERTa', 10)
    draw_box(9, 4.5, 3, 1.5, AUDIO_COLOR, 'HuBERT\n+ Reliability', 10)

    # Confidence layer (illustrative values)
    draw_box(0.25, 2.8, 2.5, 0.8, TEXT_COLOR, 'Conf: 0.95', 9)
    draw_box(4.75, 2.8, 2.5, 0.8, IMAGE_COLOR, 'Conf: 0.72', 9)
    draw_box(9.25, 2.8, 2.5, 0.8, AUDIO_COLOR, 'Conf: 0.45', 9)

    # Fusion layer
    draw_box(4, 1, 4, 1.2, FUSION_COLOR, 'Late Fusion\n(Weight: 0.7 / 0.3 / 0.0)', 10)

    # Output
    draw_box(4.5, -0.5, 3, 0.9, '#2E86AB', 'Final: Positive (92%)', 10)

    # Arrows
    arrow_style = dict(arrowstyle='->', color='gray', lw=1.5)

    # Input to processing
    ax.annotate('', xy=(1.5, 6), xytext=(1.5, 6.5), arrowprops=arrow_style)
    ax.annotate('', xy=(6, 6), xytext=(6, 6.5), arrowprops=arrow_style)
    ax.annotate('', xy=(10.5, 6), xytext=(10.5, 6.5), arrowprops=arrow_style)

    # Processing to confidence
    ax.annotate('', xy=(1.5, 3.6), xytext=(1.5, 4.5), arrowprops=arrow_style)
    ax.annotate('', xy=(6, 3.6), xytext=(6, 4.5), arrowprops=arrow_style)
    ax.annotate('', xy=(10.5, 3.6), xytext=(10.5, 4.5), arrowprops=arrow_style)

    # Confidence to fusion
    ax.annotate('', xy=(4.5, 1.6), xytext=(1.5, 2.8), arrowprops=arrow_style)
    ax.annotate('', xy=(6, 2.2), xytext=(6, 2.8), arrowprops=arrow_style)
    ax.annotate('', xy=(7.5, 1.6), xytext=(10.5, 2.8),
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5, linestyle='--'))

    # Fusion to output
    ax.annotate('', xy=(6, 0.4), xytext=(6, 1), arrowprops=arrow_style)

    # Legend text
    ax.text(10.5, 2.3, 'Filtered\n(low conf)', ha='center', fontsize=8, color='red')

    ax.set_title('System Architecture: Confidence-Filtered Late Fusion\n[Illustrative example values]',
                 fontsize=14, fontweight='bold', pad=20)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig6_architecture.png')
    plt.savefig(OUTPUT_DIR / 'fig6_architecture.pdf')
    plt.close()
    print("Generated: fig6_architecture [DIAGRAM - illustrative values]")


# ---------------------------------------------------------------------------
# Figure 7: Confusion Matrix
# ---------------------------------------------------------------------------
def fig7_confusion_matrix():
    """
    Figure 7: Confusion Matrix for TweetEval

    DATA SOURCE: results/tweeteval_benchmark.json (confusion_matrix field)
    WARNING: Without actual evaluation, this would be ESTIMATED/PLACEHOLDER
    """
    tweeteval = load_json("tweeteval_benchmark.json")

    if tweeteval and "confusion_matrix" in tweeteval:
        confusion = np.array(tweeteval["confusion_matrix"])
        data_source = "MEASURED"
        n_total = int(confusion.sum())
    else:
        # ESTIMATED: Cannot generate accurate confusion matrix without running evaluation
        print("  [ESTIMATED] Confusion matrix is approximate - run TweetEval evaluation for actual data")
        # These values are ESTIMATED based on 72.2% accuracy assumption
        # DO NOT use in publication without actual evaluation
        confusion = np.array([
            [2950, 520, 625],   # Positive (estimated)
            [380, 2920, 795],   # Neutral (estimated)
            [450, 680, 2964]    # Negative (estimated)
        ])
        data_source = "ESTIMATED"
        n_total = 12284

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(confusion, cmap='Blues')

    labels = ['Positive', 'Neutral', 'Negative']
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)

    title = 'Confusion Matrix: TweetEval Benchmark'
    if data_source == "ESTIMATED":
        title += '\n[ESTIMATED - run evaluation for actual data]'
    ax.set_title(title, fontweight='bold')

    # Add text annotations
    for i in range(3):
        for j in range(3):
            value = confusion[i, j]
            color = 'white' if value > confusion.max() * 0.5 else 'black'
            ax.text(j, i, f'{value}', ha='center', va='center',
                    fontsize=12, color=color, fontweight='bold')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Count', fontsize=10)

    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'fig7_confusion_matrix.png')
    plt.savefig(OUTPUT_DIR / 'fig7_confusion_matrix.pdf')
    plt.close()
    print(f"Generated: fig7_confusion_matrix [{data_source}]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("=" * 60)
    print("Generating Publication Figures")
    print("=" * 60)
    print(f"Results directory: {RESULTS_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("-" * 60)

    fig1_tweeteval_benchmark()
    fig2_unimodal_baselines()
    fig3_fusion_comparison()
    fig4_normalization_tradeoff()
    fig5_audio_reliability()
    fig6_architecture()
    fig7_confusion_matrix()

    print("=" * 60)
    print(f"All figures saved to: {OUTPUT_DIR}")
    print("")
    print("DATA SOURCE SUMMARY:")
    print("  - Figures load from results/*.json where available")
    print("  - [PLACEHOLDER] = needs actual evaluation run")
    print("  - [ESTIMATED] = approximate values, not measured")
    print("  - [MEASURED] = loaded from committed result files")
    print("=" * 60)
