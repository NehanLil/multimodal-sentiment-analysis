"""
Publication-Ready Evaluation Suite
===================================
Runs all evaluations needed for a research paper with statistical rigor.

This script produces:
1. TweetEval benchmark results with 95% confidence intervals
2. Multimodal ablation with all modality combinations
3. McNemar's tests for paired model comparison
4. Publication-ready LaTeX tables
5. Comprehensive JSON results

Run with: python -m evaluation.run_publication_eval
"""

import json
import os
import sys
from datetime import datetime
from typing import Dict, List

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from evaluation.eval_benchmark import (
    EVALUATION_DATASET,
    PROFANITY_CONTEXT_DATASET,
    EvaluationResult,
    evaluate_text_sentiment,
    evaluate_baseline,
    compute_all_cis,
    mcnemar_test,
    format_ci,
)
from evaluation.run_ablation import (
    generate_publication_latex,
    generate_normalization_latex,
)


# ---------------------------------------------------------------------------
# TweetEval Benchmark Evaluation
# ---------------------------------------------------------------------------
def run_tweeteval_benchmark(
    limit: int = None,
    verbose: bool = True,
    text_batch_size: int = 32,
) -> Dict:
    """
    Run evaluation on TweetEval sentiment benchmark.

    Args:
        limit: Limit samples for testing (None for full dataset)
        verbose: Print progress

    Returns:
        Dictionary with results, CIs, and comparisons
    """
    from evaluation.benchmark_loader import load_tweeteval_dataset
    from src.text_sentiment import predict_sentiment_batch
    from src.baseline_models import predict_sentiment_vader, predict_sentiment_textblob
    from src.normalizer import normalize_text
    from sklearn.metrics import accuracy_score
    from evaluation.eval_benchmark import _compute_metrics

    if verbose:
        print("=" * 70)
        print("TWEETEVAL SENTIMENT BENCHMARK")
        print("=" * 70)

    # Load dataset
    if verbose:
        print("\nLoading TweetEval test set...")
    dataset = load_tweeteval_dataset(split="test", limit=limit, verbose=verbose)

    if verbose:
        print(f"Loaded {len(dataset)} samples")

    # Prepare ground truth
    y_true = [s.true_label for s in dataset]

    # Evaluate VADER
    if verbose:
        print("\nEvaluating VADER baseline...")
    vader_preds = []
    for s in dataset:
        result = predict_sentiment_vader(s.text)
        vader_preds.append(result["label"].lower())
    vader_result = _compute_metrics("VADER", y_true, vader_preds)

    # Evaluate TextBlob
    if verbose:
        print("Evaluating TextBlob baseline...")
    textblob_preds = []
    for s in dataset:
        result = predict_sentiment_textblob(s.text)
        textblob_preds.append(result["label"].lower())
    textblob_result = _compute_metrics("TextBlob", y_true, textblob_preds)

    # Evaluate RoBERTa (raw) using batched inference for speed
    if verbose:
        print(f"Evaluating RoBERTa (raw, batch_size={text_batch_size})...")
    raw_texts = [s.text for s in dataset]
    roberta_raw_results = predict_sentiment_batch(raw_texts, batch_size=text_batch_size)
    roberta_raw_preds = [result["label"].lower() for result in roberta_raw_results]
    roberta_raw_result = _compute_metrics("RoBERTa (raw)", y_true, roberta_raw_preds)

    # Evaluate RoBERTa (normalized) using batched inference for speed
    if verbose:
        print(f"Evaluating RoBERTa + Normalization (batch_size={text_batch_size})...")
    normalized_texts = [normalize_text(s.text) for s in dataset]
    roberta_norm_results = predict_sentiment_batch(normalized_texts, batch_size=text_batch_size)
    roberta_norm_preds = [result["label"].lower() for result in roberta_norm_results]
    roberta_norm_result = _compute_metrics("RoBERTa + Norm", y_true, roberta_norm_preds)

    results = [vader_result, textblob_result, roberta_raw_result, roberta_norm_result]

    # Compute confidence intervals
    if verbose:
        print("\nComputing bootstrap confidence intervals (n=1000)...")
    ci_results = {}
    for result, preds in [
        (vader_result, vader_preds),
        (textblob_result, textblob_preds),
        (roberta_raw_result, roberta_raw_preds),
        (roberta_norm_result, roberta_norm_preds),
    ]:
        ci_results[result.config_name] = compute_all_cis(y_true, preds, n_bootstrap=1000)

    # McNemar's tests
    if verbose:
        print("Running McNemar's tests...")
    mcnemar_results = {
        "RoBERTa vs VADER": mcnemar_test(roberta_norm_preds, vader_preds, y_true),
        "RoBERTa vs TextBlob": mcnemar_test(roberta_norm_preds, textblob_preds, y_true),
        "Norm vs Raw": mcnemar_test(roberta_norm_preds, roberta_raw_preds, y_true),
    }

    # Print results
    if verbose:
        print("\n" + "-" * 70)
        print("RESULTS")
        print("-" * 70)
        print(f"{'Model':<20} {'Accuracy (95% CI)':<25} {'F1':>8}")
        print("-" * 70)
        for r in results:
            ci = ci_results[r.config_name]["accuracy"]
            print(f"{r.config_name:<20} {format_ci(ci):<25} {r.f1_macro:>8.3f}")

        print("\n" + "-" * 70)
        print("STATISTICAL COMPARISONS (McNemar's Test)")
        print("-" * 70)
        for name, mc in mcnemar_results.items():
            sig = "**" if mc["p_value"] < 0.01 else "*" if mc["p_value"] < 0.05 else ""
            print(f"{name:<25} p={mc['p_value']:.4f} {sig}")

    return {
        "results": results,
        "ci_results": ci_results,
        "mcnemar_results": mcnemar_results,
        "n_samples": len(dataset),
    }


# ---------------------------------------------------------------------------
# Multimodal Ablation
# ---------------------------------------------------------------------------
def run_multimodal_evaluation(verbose: bool = True) -> Dict:
    """
    Run true multimodal ablation with confidence intervals.

    Returns:
        Dictionary with multimodal results
    """
    from evaluation.multimodal_ablation import (
        run_multimodal_ablation,
        print_ablation_results,
        generate_ablation_latex,
    )

    if verbose:
        print("\n" + "=" * 70)
        print("MULTIMODAL ABLATION STUDY")
        print("=" * 70)

    results = run_multimodal_ablation(
        compute_cis=True,
        verbose=verbose,
    )

    if verbose:
        print_ablation_results(results)

    return {"results": results}


# ---------------------------------------------------------------------------
# Normalization Impact Study
# ---------------------------------------------------------------------------
def run_normalization_study(verbose: bool = True) -> Dict:
    """
    Detailed normalization impact analysis.
    """
    if verbose:
        print("\n" + "=" * 70)
        print("NORMALIZATION IMPACT STUDY")
        print("=" * 70)

    # General dataset
    raw_general = evaluate_text_sentiment(EVALUATION_DATASET, use_normalization=False)
    norm_general = evaluate_text_sentiment(EVALUATION_DATASET, use_normalization=True)

    # Profanity context dataset
    raw_profanity = evaluate_text_sentiment(PROFANITY_CONTEXT_DATASET, use_normalization=False)
    norm_profanity = evaluate_text_sentiment(PROFANITY_CONTEXT_DATASET, use_normalization=True)

    general_improvement = (norm_general.accuracy - raw_general.accuracy) * 100
    profanity_improvement = (norm_profanity.accuracy - raw_profanity.accuracy) * 100

    if verbose:
        print("\nGeneral Dataset:")
        print(f"  Raw:        {raw_general.accuracy:.1%}")
        print(f"  Normalized: {norm_general.accuracy:.1%}")
        print(f"  Improvement: {general_improvement:+.1f}pp")

        print("\nProfanity Context Dataset:")
        print(f"  Raw:        {raw_profanity.accuracy:.1%}")
        print(f"  Normalized: {norm_profanity.accuracy:.1%}")
        print(f"  Improvement: {profanity_improvement:+.1f}pp")

    return {
        "general": {
            "raw_accuracy": raw_general.accuracy,
            "norm_accuracy": norm_general.accuracy,
            "improvement_pp": general_improvement,
            "n_samples": raw_general.n_samples,
        },
        "profanity_context": {
            "raw_accuracy": raw_profanity.accuracy,
            "norm_accuracy": norm_profanity.accuracy,
            "improvement_pp": profanity_improvement,
            "n_samples": raw_profanity.n_samples,
        },
    }


# ---------------------------------------------------------------------------
# Save Results
# ---------------------------------------------------------------------------
def save_all_results(
    tweeteval_results: Dict,
    multimodal_results: Dict,
    normalization_results: Dict,
    output_dir: str = None,
):
    """Save all results to JSON and LaTeX files."""
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "..", "results")

    os.makedirs(output_dir, exist_ok=True)
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)

    timestamp = datetime.now().isoformat()

    # -------------------------------------------------------------------------
    # JSON Results
    # -------------------------------------------------------------------------
    json_results = {
        "metadata": {
            "timestamp": timestamp,
            "description": "Publication-ready evaluation results",
        },
        "tweeteval_benchmark": {
            "n_samples": tweeteval_results["n_samples"],
            "results": [
                {
                    "model": r.config_name,
                    "accuracy": r.accuracy,
                    "accuracy_ci_lower": tweeteval_results["ci_results"][r.config_name]["accuracy"][1],
                    "accuracy_ci_upper": tweeteval_results["ci_results"][r.config_name]["accuracy"][2],
                    "f1_macro": r.f1_macro,
                    "precision": r.precision_macro,
                    "recall": r.recall_macro,
                }
                for r in tweeteval_results["results"]
            ],
            "mcnemar_tests": {
                name: {
                    "p_value": result["p_value"],
                    "statistic": result["statistic"],
                    "significant_0.05": result["significant_0.05"],
                    "significant_0.01": result["significant_0.01"],
                }
                for name, result in tweeteval_results["mcnemar_results"].items()
            },
        },
        "multimodal_ablation": {
            "results": [
                {
                    "config": name,
                    "modalities": result.modalities_used,
                    "accuracy": result.accuracy,
                    "f1_macro": result.f1_macro,
                    "samples_with_image": result.samples_with_image,
                    "samples_with_audio": result.samples_with_audio,
                }
                for name, result in multimodal_results["results"].items()
            ]
        },
        "normalization_impact": normalization_results,
    }

    json_path = os.path.join(output_dir, "publication_results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"\nJSON saved: {json_path}")

    # -------------------------------------------------------------------------
    # LaTeX Tables
    # -------------------------------------------------------------------------

    # Table 1: TweetEval Results
    table1 = generate_publication_latex(
        results=tweeteval_results["results"],
        ci_results=tweeteval_results["ci_results"],
        mcnemar_results=tweeteval_results["mcnemar_results"],
        caption="Sentiment Classification on TweetEval Benchmark",
        label="tab:tweeteval",
    )
    table1_path = os.path.join(tables_dir, "tweeteval_results.tex")
    with open(table1_path, "w") as f:
        f.write(table1)
    print(f"LaTeX saved: {table1_path}")

    # Table 2: Multimodal Ablation
    from evaluation.multimodal_ablation import generate_ablation_latex
    table2 = generate_ablation_latex(
        multimodal_results["results"],
        caption="Multimodal Fusion Ablation Study",
        label="tab:multimodal",
    )
    table2_path = os.path.join(tables_dir, "multimodal_ablation.tex")
    with open(table2_path, "w") as f:
        f.write(table2)
    print(f"LaTeX saved: {table2_path}")

    # Table 3: Normalization Impact
    norm = normalization_results["profanity_context"]
    table3 = generate_normalization_latex(
        raw_acc=norm["raw_accuracy"],
        norm_acc=norm["norm_accuracy"],
        raw_f1=norm["raw_accuracy"],  # Simplified - use accuracy
        norm_f1=norm["norm_accuracy"],
        dataset_name="Profanity Context",
    )
    table3_path = os.path.join(tables_dir, "normalization_impact.tex")
    with open(table3_path, "w") as f:
        f.write(table3)
    print(f"LaTeX saved: {table3_path}")


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main():
    """Run complete publication evaluation suite."""
    print("=" * 70)
    print("PUBLICATION-READY EVALUATION SUITE")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print()

    # Check for datasets package
    try:
        import datasets
        has_datasets = True
    except ImportError:
        has_datasets = False
        print("WARNING: 'datasets' package not found. Install with: pip install datasets")
        print("         TweetEval benchmark will be skipped.\n")

    # Run TweetEval benchmark
    if has_datasets:
        try:
            tweeteval_results = run_tweeteval_benchmark(
                limit=None,  # Full dataset; use limit=100 for testing
                verbose=True,
            )
        except Exception as e:
            print(f"TweetEval evaluation failed: {e}")
            tweeteval_results = None
    else:
        tweeteval_results = None

    # Run multimodal ablation
    try:
        multimodal_results = run_multimodal_evaluation(verbose=True)
    except Exception as e:
        print(f"Multimodal evaluation failed: {e}")
        multimodal_results = {"results": {}}

    # Run normalization study
    normalization_results = run_normalization_study(verbose=True)

    # Save all results
    print("\n" + "=" * 70)
    print("SAVING RESULTS")
    print("=" * 70)

    if tweeteval_results:
        save_all_results(
            tweeteval_results=tweeteval_results,
            multimodal_results=multimodal_results,
            normalization_results=normalization_results,
        )
    else:
        print("Skipping result saving (TweetEval not available)")

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)

    # Summary
    print("\nSummary:")
    if tweeteval_results:
        best = max(tweeteval_results["results"], key=lambda x: x.accuracy)
        print(f"  TweetEval best: {best.config_name} ({best.accuracy:.1%})")
    print(f"  Normalization impact: {normalization_results['profanity_context']['improvement_pp']:+.1f}pp")
    if multimodal_results["results"]:
        mm_results = list(multimodal_results["results"].values())
        if mm_results:
            best_mm = max(mm_results, key=lambda x: x.accuracy)
            print(f"  Multimodal best: {best_mm.config_name} ({best_mm.accuracy:.1%})")


if __name__ == "__main__":
    main()
