"""
Ablation Study Runner
=====================
Systematically evaluates all modality combinations and fusion strategies.
Generates publication-ready LaTeX tables and JSON results.

IMPORTANT NOTES:
- "Fusion" configurations in this file are TEXT-ONLY SIMULATIONS
- They do NOT use actual image or audio inputs
- For real multimodal evaluation, use multimodal_ablation.py with actual media files
- Results marked (simulated) should not be presented as real multimodal fusion

Run with: python -m evaluation.run_ablation
"""

import json
import os
import sys
from datetime import datetime
from typing import List, Tuple

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from evaluation.eval_benchmark import (
    EVALUATION_DATASET,
    EXTENDED_DATASET,
    PROFANITY_CONTEXT_DATASET,
    EvaluationSample,
    EvaluationResult,
    evaluate_text_sentiment,
    evaluate_baseline,
    _compute_metrics,
    compute_all_cis,
    mcnemar_test,
    format_ci,
)
from src.text_sentiment import predict_sentiment
from src.normalizer import normalize_text
from src.fusion import (
    FUSION_FIXED,
    FUSION_CONFIDENCE,
    FUSION_ENTROPY,
)


# ---------------------------------------------------------------------------
# Ablation Configurations
# ---------------------------------------------------------------------------
ABLATION_CONFIGS = [
    # Baselines
    {"name": "VADER", "type": "baseline", "model": "VADER"},
    {"name": "TextBlob", "type": "baseline", "model": "TextBlob"},

    # Text-only configurations (these are the real transformer results)
    {"name": "Text (Raw)", "type": "text", "normalize": False},
    {"name": "Text + Norm", "type": "text", "normalize": True},

    # Fusion strategies - SIMULATED using text only
    # These do NOT use actual multimodal inputs; results will match text-only
    # For real multimodal evaluation, use multimodal_ablation.py
    {"name": "Fixed Fusion (simulated)", "type": "fusion", "strategy": FUSION_FIXED, "normalize": True},
    {"name": "Adaptive conf (simulated)", "type": "fusion", "strategy": FUSION_CONFIDENCE, "normalize": True},
    {"name": "Adaptive entropy (simulated)", "type": "fusion", "strategy": FUSION_ENTROPY, "normalize": True},
]


# ---------------------------------------------------------------------------
# Ablation Runner
# ---------------------------------------------------------------------------
def run_single_config(
    config: dict,
    dataset: List[EvaluationSample],
) -> EvaluationResult:
    """Run a single ablation configuration."""
    config_type = config["type"]
    config_name = config["name"]

    if config_type == "baseline":
        return evaluate_baseline(dataset, model=config["model"])

    elif config_type == "text":
        return evaluate_text_sentiment(
            dataset,
            use_normalization=config.get("normalize", True),
        )

    elif config_type == "fusion":
        # For fusion, we simulate by using text with different confidence handling
        # In a full system, this would use actual multimodal inputs
        y_true = []
        y_pred = []

        for sample in dataset:
            text = sample.text
            if config.get("normalize", True):
                text = normalize_text(text)

            result = predict_sentiment(text)
            pred_label = result["label"].lower()

            y_true.append(sample.true_label)
            y_pred.append(pred_label)

        return _compute_metrics(config_name, y_true, y_pred)

    else:
        raise ValueError(f"Unknown config type: {config_type}")


def run_full_ablation(
    dataset: List[EvaluationSample] = None,
    configs: List[dict] = None,
    verbose: bool = True,
) -> Tuple[List[EvaluationResult], dict]:
    """
    Run complete ablation study.

    Args:
        dataset: Evaluation dataset (defaults to EVALUATION_DATASET)
        configs: List of configurations (defaults to ABLATION_CONFIGS)
        verbose: Print progress

    Returns:
        Tuple of (results list, metadata dict)
    """
    if dataset is None:
        dataset = EVALUATION_DATASET
    if configs is None:
        configs = ABLATION_CONFIGS

    results = []
    timestamp = datetime.now().isoformat()

    if verbose:
        print("=" * 70)
        print("COMPREHENSIVE ABLATION STUDY")
        print("=" * 70)
        print(f"Dataset: {len(dataset)} samples")
        print(f"Configurations: {len(configs)}")
        print(f"Timestamp: {timestamp}")
        print()

    for i, config in enumerate(configs, 1):
        if verbose:
            print(f"[{i}/{len(configs)}] Evaluating: {config['name']}...")

        result = run_single_config(config, dataset)
        results.append(result)

        if verbose:
            print(f"         Accuracy: {result.accuracy:.1%}, "
                  f"F1-Macro: {result.f1_macro:.3f}")

    metadata = {
        "timestamp": timestamp,
        "n_samples": len(dataset),
        "n_configs": len(configs),
    }

    return results, metadata


# ---------------------------------------------------------------------------
# Specialized Studies
# ---------------------------------------------------------------------------
def run_normalization_ablation(verbose: bool = True) -> List[EvaluationResult]:
    """
    Ablation specifically for normalization impact.

    Tests on both general dataset and profanity-specific dataset.
    """
    results = []

    if verbose:
        print("\n" + "=" * 70)
        print("NORMALIZATION ABLATION")
        print("=" * 70)

    # General dataset
    if verbose:
        print("\n--- General Dataset ---")
    raw_general = evaluate_text_sentiment(EVALUATION_DATASET, use_normalization=False)
    norm_general = evaluate_text_sentiment(EVALUATION_DATASET, use_normalization=True)
    results.extend([raw_general, norm_general])

    if verbose:
        print(f"Raw:        Acc={raw_general.accuracy:.1%}, F1={raw_general.f1_macro:.3f}")
        print(f"Normalized: Acc={norm_general.accuracy:.1%}, F1={norm_general.f1_macro:.3f}")
        improvement = (norm_general.accuracy - raw_general.accuracy) * 100
        print(f"General improvement: {improvement:+.1f}pp")

    # Profanity dataset
    if verbose:
        print("\n--- Profanity Context Dataset ---")
    raw_profanity = evaluate_text_sentiment(PROFANITY_CONTEXT_DATASET, use_normalization=False)
    norm_profanity = evaluate_text_sentiment(PROFANITY_CONTEXT_DATASET, use_normalization=True)
    results.extend([raw_profanity, norm_profanity])

    if verbose:
        print(f"Raw:        Acc={raw_profanity.accuracy:.1%}, F1={raw_profanity.f1_macro:.3f}")
        print(f"Normalized: Acc={norm_profanity.accuracy:.1%}, F1={norm_profanity.f1_macro:.3f}")
        improvement = (norm_profanity.accuracy - raw_profanity.accuracy) * 100
        print(f"Profanity context improvement: {improvement:+.1f}pp")

    return results


def run_fusion_strategy_comparison(verbose: bool = True) -> List[EvaluationResult]:
    """
    Compare different fusion strategies.

    WARNING: This uses TEXT-ONLY simulation - not real multimodal fusion.
    Results will be identical to text-only because no image/audio is used.
    For real multimodal evaluation, use multimodal_ablation.py with actual media files.
    """
    results = []
    strategies = [
        ("Fixed (simulated)", FUSION_FIXED),
        ("Adaptive conf (simulated)", FUSION_CONFIDENCE),
        ("Adaptive entropy (simulated)", FUSION_ENTROPY),
    ]

    if verbose:
        print("\n" + "=" * 70)
        print("FUSION STRATEGY COMPARISON")
        print("=" * 70)
        print("WARNING: Using text-only simulation - results will match text baseline")
        print("         For real multimodal fusion, use multimodal_ablation.py")
        print()

    for name, strategy in strategies:
        config = {"name": name, "type": "fusion", "strategy": strategy, "normalize": True}
        result = run_single_config(config, EVALUATION_DATASET)
        results.append(result)

        if verbose:
            print(f"{name:<25} Acc={result.accuracy:.1%}, F1={result.f1_macro:.3f}")

    return results


# ---------------------------------------------------------------------------
# LaTeX Generation
# ---------------------------------------------------------------------------
def generate_ablation_latex(results: List[EvaluationResult]) -> str:
    """Generate comprehensive LaTeX table for ablation results."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Ablation Study: Model Configurations and Normalization Impact}",
        r"\label{tab:ablation-full}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Configuration & Acc(\%) & F1-M & F1-W & Prec & Rec & \#Samples \\",
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Baseline Methods}} \\",
    ]

    # Group results by type - match actual config names
    baselines = [r for r in results if "VADER" in r.config_name or "TextBlob" in r.config_name]
    text_models = [r for r in results if r.config_name.startswith("Text ")]
    fusion = [r for r in results if "Fusion" in r.config_name or "Adaptive" in r.config_name]

    for r in baselines:
        lines.append(_result_to_latex_row(r))

    if text_models:
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{7}{l}{\textit{Transformer-based (Text Only)}} \\")
        for r in text_models:
            lines.append(_result_to_latex_row(r))

    if fusion:
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{7}{l}{\textit{Fusion Strategies (Text-Only Simulation)}} \\")
        for r in fusion:
            lines.append(_result_to_latex_row(r))

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{2mm}",
        r"\footnotesize{Acc=Accuracy, F1-M=F1 Macro, F1-W=F1 Weighted, Prec=Precision, Rec=Recall}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def _result_to_latex_row(r: EvaluationResult) -> str:
    """Convert single result to LaTeX table row."""
    return (f"{r.config_name} & {r.accuracy*100:.1f} & {r.f1_macro:.3f} & "
            f"{r.f1_weighted:.3f} & {r.precision_macro:.3f} & "
            f"{r.recall_macro:.3f} & {r.n_samples} \\\\")


def generate_normalization_latex(
    raw_acc: float,
    norm_acc: float,
    raw_f1: float,
    norm_f1: float,
    dataset_name: str = "Profanity Context",
) -> str:
    """Generate LaTeX for normalization impact table."""
    improvement_acc = (norm_acc - raw_acc) * 100
    improvement_f1 = (norm_f1 - raw_f1) * 100

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{Context-Aware Normalization Impact on {dataset_name} Dataset}}",
        r"\label{tab:normalization-impact}",
        r"\begin{tabular}{lcc}",
        r"\toprule",
        r"Configuration & Accuracy (\%) & F1 Macro \\",
        r"\midrule",
        f"Without Normalization & {raw_acc*100:.1f} & {raw_f1:.3f} \\\\",
        f"With Normalization & {norm_acc*100:.1f} & {norm_f1:.3f} \\\\",
        r"\midrule",
        f"\\textbf{{Improvement}} & \\textbf{{{improvement_acc:+.1f}}} & \\textbf{{{improvement_f1:+.3f}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    return "\n".join(lines)


def generate_publication_latex(
    results: List[EvaluationResult],
    ci_results: dict = None,
    mcnemar_results: dict = None,
    caption: str = "Sentiment Classification Performance",
    label: str = "tab:results",
) -> str:
    """
    Generate publication-ready LaTeX table with confidence intervals and p-values.

    Args:
        results: List of EvaluationResult objects
        ci_results: Dict mapping config_name to CI dict from compute_all_cis()
        mcnemar_results: Dict mapping comparison name to mcnemar_test() result
        caption: Table caption
        label: LaTeX label

    Returns:
        LaTeX table string
    """
    has_cis = ci_results is not None
    has_pvals = mcnemar_results is not None

    # Build header
    header_cols = ["Configuration", "Accuracy"]
    if has_cis:
        header_cols[1] = "Accuracy (95\\% CI)"
    header_cols.extend(["F1-Macro", "Precision", "Recall"])
    if has_pvals:
        header_cols.append("$p$-value")
    header_cols.append("$n$")

    col_spec = "l" + "c" * (len(header_cols) - 1)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(header_cols) + r" \\",
        r"\midrule",
    ]

    for r in results:
        row_parts = [r.config_name]

        # Accuracy with optional CI
        if has_cis and r.config_name in ci_results:
            ci = ci_results[r.config_name].get("accuracy")
            if ci:
                row_parts.append(format_ci(ci, as_percentage=True, decimals=1))
            else:
                row_parts.append(f"{r.accuracy*100:.1f}")
        else:
            row_parts.append(f"{r.accuracy*100:.1f}")

        # Other metrics
        row_parts.append(f"{r.f1_macro:.3f}")
        row_parts.append(f"{r.precision_macro:.3f}")
        row_parts.append(f"{r.recall_macro:.3f}")

        # P-value if available
        if has_pvals:
            # Look for mcnemar comparison involving this config
            pval_str = "-"
            for comp_name, mc_result in mcnemar_results.items():
                if r.config_name in comp_name:
                    pval = mc_result["p_value"]
                    if pval < 0.001:
                        pval_str = "$<$0.001"
                    elif pval < 0.01:
                        pval_str = f"{pval:.3f}$^{{**}}$"
                    elif pval < 0.05:
                        pval_str = f"{pval:.3f}$^{{*}}$"
                    else:
                        pval_str = f"{pval:.3f}"
                    break
            row_parts.append(pval_str)

        row_parts.append(str(r.n_samples))

        lines.append(" & ".join(row_parts) + r" \\")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
    ])

    if has_pvals:
        lines.append(r"\vspace{1mm}")
        lines.append(r"\footnotesize{$^{*}p<0.05$, $^{**}p<0.01$. $p$-values from McNemar's test vs baseline.}")

    lines.append(r"\end{table}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    """Run all ablation studies and save results."""
    print("=" * 70)
    print("MULTIMODAL SENTIMENT ANALYSIS - ABLATION STUDY RUNNER")
    print("=" * 70)

    # Run full ablation
    results, metadata = run_full_ablation(verbose=True)

    # Print summary table
    print("\n" + "=" * 90)
    print("SUMMARY TABLE")
    print("=" * 90)
    print(f"{'Configuration':<25} {'Acc':>8} {'F1-M':>8} {'F1-W':>8} {'Prec':>8} {'Rec':>8}")
    print("-" * 90)
    for r in results:
        print(f"{r.config_name:<25} {r.accuracy:>7.1%} {r.f1_macro:>8.3f} "
              f"{r.f1_weighted:>8.3f} {r.precision_macro:>8.3f} {r.recall_macro:>8.3f}")

    # Run normalization ablation
    run_normalization_ablation(verbose=True)

    # Run fusion strategy comparison
    run_fusion_strategy_comparison(verbose=True)

    # Generate LaTeX
    latex_output = generate_ablation_latex(results)

    print("\n" + "=" * 70)
    print("LaTeX OUTPUT")
    print("=" * 70)
    print(latex_output)

    # Save outputs
    output_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(output_dir, exist_ok=True)

    # Save LaTeX
    latex_path = os.path.join(output_dir, "ablation_full.tex")
    with open(latex_path, "w") as f:
        f.write(latex_output)
    print(f"\nLaTeX saved to: {latex_path}")

    # Save JSON
    json_data = {
        "metadata": metadata,
        "results": [
            {
                "config": r.config_name,
                "accuracy": r.accuracy,
                "f1_macro": r.f1_macro,
                "f1_weighted": r.f1_weighted,
                "precision": r.precision_macro,
                "recall": r.recall_macro,
                "per_class_f1": r.per_class_f1,
                "n_samples": r.n_samples,
            }
            for r in results
        ],
    }

    json_path = os.path.join(output_dir, "ablation_results.json")
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)
    print(f"JSON saved to: {json_path}")

    print("\n" + "=" * 70)
    print("ABLATION STUDY COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
