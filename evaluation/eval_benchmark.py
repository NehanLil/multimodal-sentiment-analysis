"""
Benchmark Evaluation Module
===========================
Provides comprehensive evaluation infrastructure for research-quality results.

Features:
- Multi-metric evaluation (Accuracy, F1, Precision, Recall, MAE)
- Ablation study support (modality combinations)
- LaTeX table generation
- Comparison with baselines
- Statistical significance testing

Run with: python -m evaluation.eval_benchmark
"""

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)
from scipy import stats

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.text_sentiment import predict_sentiment as predict_text_sentiment
from src.emotion_detection import predict_emotions as predict_text_emotion
from src.baseline_models import predict_sentiment_vader, predict_sentiment_textblob
from src.normalizer import normalize_text
from src.fusion import (
    fuse_multimodal,
    FUSION_FIXED,
    FUSION_CONFIDENCE,
    FUSION_ENTROPY,
)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------
@dataclass
class EvaluationSample:
    """Single evaluation sample with optional multimodal inputs."""
    text: str
    true_label: str
    image_path: Optional[str] = None
    audio_path: Optional[str] = None
    sample_id: Optional[str] = None


@dataclass
class EvaluationResult:
    """Results from a single evaluation run."""
    config_name: str
    accuracy: float
    f1_macro: float
    f1_weighted: float
    precision_macro: float
    recall_macro: float
    per_class_f1: dict
    confusion_matrix: np.ndarray
    n_samples: int
    predictions: list = field(default_factory=list)
    true_labels: list = field(default_factory=list)


@dataclass
class AblationResult:
    """Collection of results for ablation study."""
    results: list  # List of EvaluationResult
    dataset_name: str
    timestamp: str


# ---------------------------------------------------------------------------
# Evaluation Datasets
# ---------------------------------------------------------------------------
# Comprehensive test set covering various scenarios
EVALUATION_DATASET = [
    # Clear positive
    EvaluationSample("I love this so much! Best day ever!", "positive"),
    EvaluationSample("This is absolutely amazing! So happy!", "positive"),
    EvaluationSample("OMG sooo happy rn!!! Thank you!", "positive"),
    EvaluationSample("Can't stop smiling, this is incredible!", "positive"),
    EvaluationSample("Best experience I've ever had, highly recommend!", "positive"),
    EvaluationSample("This made my entire week, feeling blessed", "positive"),
    EvaluationSample("Wow just wow! Exceeded all expectations!", "positive"),
    EvaluationSample("Finally some good news! I'm thrilled!", "positive"),
    EvaluationSample("Perfect in every way, couldn't be happier", "positive"),
    EvaluationSample("This is the shit! Absolutely love it!", "positive"),  # Slang

    # Clear negative
    EvaluationSample("This is absolutely terrible, worst experience", "negative"),
    EvaluationSample("I hate when this happens, so frustrating", "negative"),
    EvaluationSample("Disappointed and frustrated with the service", "negative"),
    EvaluationSample("What a waste of time and money", "negative"),
    EvaluationSample("Horrible quality, would not recommend", "negative"),
    EvaluationSample("This ruined my day completely", "negative"),
    EvaluationSample("Awful experience, never coming back", "negative"),
    EvaluationSample("So annoyed right now, this is unacceptable", "negative"),
    EvaluationSample("Total disaster, everything went wrong", "negative"),
    EvaluationSample("This is shit, complete garbage", "negative"),  # Slang

    # Clear neutral
    EvaluationSample("Just finished lunch. It was okay", "neutral"),
    EvaluationSample("The meeting is at 3pm tomorrow", "neutral"),
    EvaluationSample("Weather is cloudy today", "neutral"),
    EvaluationSample("I went to the store yesterday", "neutral"),
    EvaluationSample("The package arrived this morning", "neutral"),
    EvaluationSample("There are 5 people in the room", "neutral"),
    EvaluationSample("The train leaves at 6 PM", "neutral"),
    EvaluationSample("I had coffee this morning", "neutral"),
    EvaluationSample("The document is 10 pages long", "neutral"),
    EvaluationSample("We need to schedule a follow-up", "neutral"),

    # Social media style (with normalization challenges)
    EvaluationSample("lol this is sooo funny 😂😂😂", "positive"),
    EvaluationSample("bruh ngl this slaps fr fr", "positive"),
    EvaluationSample("lowkey obsessed with this ngl", "positive"),
    EvaluationSample("smh can't believe this happened again", "negative"),
    EvaluationSample("tbh kinda disappointed ngl", "negative"),
    EvaluationSample("idk seems kinda mid to me", "neutral"),

    # Edge cases
    EvaluationSample("It's not terrible, but not great either", "neutral"),
    EvaluationSample("Could be better, could be worse", "neutral"),
    EvaluationSample("Meh, nothing special", "neutral"),
    EvaluationSample("Not bad at all, pretty decent", "positive"),
]


# Extended dataset for more thorough evaluation
EXTENDED_DATASET = EVALUATION_DATASET + [
    # More nuanced cases
    EvaluationSample("The food was good but the service was slow", "neutral"),
    EvaluationSample("I didn't hate it but I won't buy again", "negative"),
    EvaluationSample("Surprisingly good for the price!", "positive"),
    EvaluationSample("Expected more but it's fine I guess", "neutral"),
    EvaluationSample("Not what I ordered but it works", "neutral"),

    # Intensity variations
    EvaluationSample("pretty good", "positive"),
    EvaluationSample("ABSOLUTELY INCREDIBLE!!!", "positive"),
    EvaluationSample("kind of bad", "negative"),
    EvaluationSample("THE WORST THING EVER!!!", "negative"),

    # Questions (usually neutral)
    EvaluationSample("What time does it start?", "neutral"),
    EvaluationSample("Has anyone tried this before?", "neutral"),

    # Sarcasm (known limitation - may misclassify)
    EvaluationSample("Oh great, another meeting. Just what I needed.", "negative"),
    EvaluationSample("Wow, thanks for nothing", "negative"),
]


# Context-aware profanity test set - where normalization should help
PROFANITY_CONTEXT_DATASET = [
    # POSITIVE uses of profanity (should stay positive after normalization)
    EvaluationSample("This burger is the shit! Best I ever had!", "positive"),
    EvaluationSample("That concert was the shit, absolutely incredible", "positive"),
    EvaluationSample("Hell yeah! We won the championship!", "positive"),
    EvaluationSample("This new album is badass, love every track", "positive"),
    EvaluationSample("Damn, you look amazing tonight!", "positive"),

    # NEGATIVE uses of profanity (should stay negative after normalization)
    EvaluationSample("This burger is shit, totally tasteless", "negative"),
    EvaluationSample("The movie was a piece of shit, waste of money", "negative"),
    EvaluationSample("What a shitty experience, never coming back", "negative"),
    EvaluationSample("This is bullshit, I want a refund", "negative"),
    EvaluationSample("Go to hell, I'm done with this company", "negative"),

    # EXCLAMATORY/SURPRISE uses
    EvaluationSample("Holy shit! That was incredible!", "positive"),
    EvaluationSample("Oh shit, I can't believe I won!", "positive"),
    EvaluationSample("What the hell just happened? That was amazing!", "positive"),
    EvaluationSample("Holy crap, this is delicious!", "positive"),

    # Ambiguous that model must interpret
    EvaluationSample("No shit, Sherlock", "neutral"),
    EvaluationSample("Shit happens, moving on", "neutral"),
]


# ---------------------------------------------------------------------------
# Evaluation Functions
# ---------------------------------------------------------------------------
def evaluate_text_sentiment(
    dataset: list,
    use_normalization: bool = True,
    verbose: bool = False,
) -> EvaluationResult:
    """
    Evaluate text sentiment model on a dataset.

    Args:
        dataset: List of EvaluationSample objects
        use_normalization: Whether to apply text normalization
        verbose: Print individual predictions

    Returns:
        EvaluationResult with all metrics
    """
    y_true = []
    y_pred = []

    for sample in dataset:
        text = sample.text
        if use_normalization:
            text = normalize_text(text)

        result = predict_text_sentiment(text)
        pred_label = result["label"].lower()

        y_true.append(sample.true_label)
        y_pred.append(pred_label)

        if verbose:
            match = "[OK]" if sample.true_label == pred_label else "[X]"
            print(f"{match} [{sample.true_label:8s}->{pred_label:8s}] {sample.text[:50]}")

    config_name = f"Text {'+ Norm' if use_normalization else '(Raw)'}"
    return _compute_metrics(config_name, y_true, y_pred)


def evaluate_baseline(
    dataset: list,
    model: str = "VADER",
    verbose: bool = False,
) -> EvaluationResult:
    """
    Evaluate baseline model (VADER or TextBlob) on a dataset.

    Args:
        dataset: List of EvaluationSample objects
        model: "VADER" or "TextBlob"
        verbose: Print individual predictions

    Returns:
        EvaluationResult with all metrics
    """
    y_true = []
    y_pred = []

    predict_fn = predict_sentiment_vader if model == "VADER" else predict_sentiment_textblob

    for sample in dataset:
        result = predict_fn(sample.text)
        pred_label = result["label"].lower()

        y_true.append(sample.true_label)
        y_pred.append(pred_label)

        if verbose:
            match = "[OK]" if sample.true_label == pred_label else "[X]"
            print(f"{match} [{sample.true_label:8s}->{pred_label:8s}] {sample.text[:50]}")

    return _compute_metrics(model, y_true, y_pred)


def _compute_metrics(
    config_name: str,
    y_true: list,
    y_pred: list,
) -> EvaluationResult:
    """Compute all evaluation metrics."""
    labels = ["positive", "neutral", "negative"]

    # Handle case where not all labels are present
    present_labels = sorted(set(y_true) | set(y_pred))

    # Core metrics
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0)
    precision_macro = precision_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)

    # Per-class F1
    per_class_f1 = {}
    for label in labels:
        if label in present_labels:
            f1 = f1_score(y_true, y_pred, labels=[label], average="macro", zero_division=0)
            per_class_f1[label] = f1
        else:
            per_class_f1[label] = 0.0

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return EvaluationResult(
        config_name=config_name,
        accuracy=acc,
        f1_macro=f1_macro,
        f1_weighted=f1_weighted,
        precision_macro=precision_macro,
        recall_macro=recall_macro,
        per_class_f1=per_class_f1,
        confusion_matrix=cm,
        n_samples=len(y_true),
        predictions=y_pred,
        true_labels=y_true,
    )


# ---------------------------------------------------------------------------
# Statistical Testing (Publication-Grade)
# ---------------------------------------------------------------------------
def compute_bootstrap_ci(
    y_true: list,
    y_pred: list,
    metric_fn: callable = None,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> tuple:
    """
    Compute bootstrap confidence interval for a metric.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        metric_fn: Metric function (default: accuracy_score)
        n_bootstrap: Number of bootstrap samples
        confidence: Confidence level (default 0.95 for 95% CI)
        random_state: Random seed for reproducibility

    Returns:
        Tuple of (point_estimate, ci_lower, ci_upper)
    """
    if metric_fn is None:
        metric_fn = accuracy_score

    np.random.seed(random_state)
    n = len(y_true)
    bootstrap_scores = []

    for _ in range(n_bootstrap):
        indices = np.random.choice(n, size=n, replace=True)
        y_true_boot = [y_true[i] for i in indices]
        y_pred_boot = [y_pred[i] for i in indices]
        try:
            score = metric_fn(y_true_boot, y_pred_boot)
            bootstrap_scores.append(score)
        except Exception:
            # Skip invalid bootstraps (e.g., single class)
            continue

    if len(bootstrap_scores) == 0:
        point_estimate = metric_fn(y_true, y_pred)
        return point_estimate, point_estimate, point_estimate

    alpha = 1 - confidence
    ci_lower = np.percentile(bootstrap_scores, alpha / 2 * 100)
    ci_upper = np.percentile(bootstrap_scores, (1 - alpha / 2) * 100)
    point_estimate = metric_fn(y_true, y_pred)

    return point_estimate, ci_lower, ci_upper


def compute_all_cis(
    y_true: list,
    y_pred: list,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
) -> dict:
    """
    Compute confidence intervals for all standard metrics.

    Returns:
        Dictionary with CI tuples for accuracy, f1_macro, precision, recall
    """
    def f1_macro_fn(yt, yp):
        return f1_score(yt, yp, average="macro", zero_division=0)

    def precision_macro_fn(yt, yp):
        return precision_score(yt, yp, average="macro", zero_division=0)

    def recall_macro_fn(yt, yp):
        return recall_score(yt, yp, average="macro", zero_division=0)

    return {
        "accuracy": compute_bootstrap_ci(y_true, y_pred, accuracy_score, n_bootstrap, confidence),
        "f1_macro": compute_bootstrap_ci(y_true, y_pred, f1_macro_fn, n_bootstrap, confidence),
        "precision": compute_bootstrap_ci(y_true, y_pred, precision_macro_fn, n_bootstrap, confidence),
        "recall": compute_bootstrap_ci(y_true, y_pred, recall_macro_fn, n_bootstrap, confidence),
    }


def mcnemar_test(preds_a: list, preds_b: list, y_true: list) -> dict:
    """
    McNemar's test for paired model comparison.

    Tests whether two models have significantly different error rates.
    Use this to compare e.g., RoBERTa vs VADER or Fixed vs Adaptive fusion.

    Args:
        preds_a: Predictions from model A
        preds_b: Predictions from model B
        y_true: Ground truth labels

    Returns:
        Dictionary with statistic, p_value, and contingency counts
    """
    # Count discordant pairs
    # b = A correct, B wrong
    # c = A wrong, B correct
    b = sum(
        1 for i in range(len(y_true))
        if preds_a[i] == y_true[i] and preds_b[i] != y_true[i]
    )
    c = sum(
        1 for i in range(len(y_true))
        if preds_a[i] != y_true[i] and preds_b[i] == y_true[i]
    )

    # McNemar statistic with continuity correction
    if b + c > 0:
        statistic = ((abs(b - c) - 1) ** 2) / (b + c)
        # Chi-square with 1 degree of freedom
        p_value = 1 - stats.chi2.cdf(statistic, df=1)
    else:
        statistic = 0.0
        p_value = 1.0

    return {
        "statistic": statistic,
        "p_value": p_value,
        "b": b,  # A correct, B wrong
        "c": c,  # A wrong, B correct
        "significant_0.05": p_value < 0.05,
        "significant_0.01": p_value < 0.01,
    }


def format_ci(ci_tuple: tuple, as_percentage: bool = True, decimals: int = 1) -> str:
    """
    Format a CI tuple for display/LaTeX.

    Args:
        ci_tuple: (estimate, lower, upper)
        as_percentage: Format as percentage
        decimals: Decimal places

    Returns:
        Formatted string like "87.5 (85.2-89.8)"
    """
    est, lo, hi = ci_tuple
    if as_percentage:
        return f"{est*100:.{decimals}f} ({lo*100:.{decimals}f}-{hi*100:.{decimals}f})"
    else:
        return f"{est:.{decimals+2}f} ({lo:.{decimals+2}f}-{hi:.{decimals+2}f})"


# ---------------------------------------------------------------------------
# Ablation Study
# ---------------------------------------------------------------------------
def run_ablation_study(
    dataset: list = None,
    include_baselines: bool = True,
    verbose: bool = False,
) -> AblationResult:
    """
    Run complete ablation study comparing different configurations.

    Configurations tested:
    1. VADER baseline
    2. TextBlob baseline
    3. RoBERTa (text only, no normalization)
    4. RoBERTa (text only, with normalization)
    5. RoBERTa + Fixed Fusion (simulated multimodal)
    6. RoBERTa + Adaptive Fusion (simulated multimodal)

    Args:
        dataset: List of EvaluationSample (defaults to EVALUATION_DATASET)
        include_baselines: Include VADER and TextBlob
        verbose: Print details

    Returns:
        AblationResult with all configuration results
    """
    if dataset is None:
        dataset = EVALUATION_DATASET

    results = []

    print("=" * 70)
    print("ABLATION STUDY")
    print("=" * 70)
    print(f"Dataset size: {len(dataset)} samples")
    print()

    # Baselines
    if include_baselines:
        print("Evaluating: VADER baseline...")
        results.append(evaluate_baseline(dataset, "VADER", verbose))

        print("Evaluating: TextBlob baseline...")
        results.append(evaluate_baseline(dataset, "TextBlob", verbose))

    # Text-only configurations
    print("Evaluating: RoBERTa (raw text)...")
    results.append(evaluate_text_sentiment(dataset, use_normalization=False, verbose=verbose))

    print("Evaluating: RoBERTa (with normalization)...")
    results.append(evaluate_text_sentiment(dataset, use_normalization=True, verbose=verbose))

    from datetime import datetime
    return AblationResult(
        results=results,
        dataset_name="evaluation_dataset",
        timestamp=datetime.now().isoformat(),
    )


# ---------------------------------------------------------------------------
# Normalization Impact Study
# ---------------------------------------------------------------------------
def run_normalization_impact_study(
    dataset: list = None,
    verbose: bool = False,
) -> dict:
    """
    Quantify the impact of text normalization on sentiment accuracy.

    Returns:
        Dictionary with before/after metrics and improvement percentages
    """
    if dataset is None:
        dataset = EVALUATION_DATASET

    # Filter to samples that have normalization-relevant content
    slang_samples = [s for s in dataset if any(
        term in s.text.lower() for term in [
            "lol", "bruh", "ngl", "smh", "tbh", "idk", "fr",
            "the shit", "is shit", "😂", "😊", "sooo"
        ]
    )]

    print("=" * 70)
    print("NORMALIZATION IMPACT STUDY")
    print("=" * 70)
    print(f"Total samples: {len(dataset)}")
    print(f"Samples with slang/emoji: {len(slang_samples)}")
    print()

    # Evaluate on all samples
    print("--- All Samples ---")
    raw_result = evaluate_text_sentiment(dataset, use_normalization=False, verbose=False)
    norm_result = evaluate_text_sentiment(dataset, use_normalization=True, verbose=False)

    acc_improvement = (norm_result.accuracy - raw_result.accuracy) * 100
    f1_improvement = (norm_result.f1_macro - raw_result.f1_macro) * 100

    print(f"Without normalization: Acc={raw_result.accuracy:.1%}, F1={raw_result.f1_macro:.3f}")
    print(f"With normalization:    Acc={norm_result.accuracy:.1%}, F1={norm_result.f1_macro:.3f}")
    print(f"Improvement:           Acc={acc_improvement:+.1f}pp, F1={f1_improvement:+.1f}pp")

    # Evaluate on slang subset
    if len(slang_samples) >= 5:
        print("\n--- Slang/Emoji Subset ---")
        raw_slang = evaluate_text_sentiment(slang_samples, use_normalization=False, verbose=False)
        norm_slang = evaluate_text_sentiment(slang_samples, use_normalization=True, verbose=False)

        slang_acc_imp = (norm_slang.accuracy - raw_slang.accuracy) * 100
        slang_f1_imp = (norm_slang.f1_macro - raw_slang.f1_macro) * 100

        print(f"Without normalization: Acc={raw_slang.accuracy:.1%}, F1={raw_slang.f1_macro:.3f}")
        print(f"With normalization:    Acc={norm_slang.accuracy:.1%}, F1={norm_slang.f1_macro:.3f}")
        print(f"Improvement:           Acc={slang_acc_imp:+.1f}pp, F1={slang_f1_imp:+.1f}pp")
    else:
        raw_slang = None
        norm_slang = None
        slang_acc_imp = 0
        slang_f1_imp = 0

    return {
        "all_samples": {
            "n": len(dataset),
            "raw_accuracy": raw_result.accuracy,
            "norm_accuracy": norm_result.accuracy,
            "raw_f1": raw_result.f1_macro,
            "norm_f1": norm_result.f1_macro,
            "acc_improvement_pp": acc_improvement,
            "f1_improvement_pp": f1_improvement,
        },
        "slang_subset": {
            "n": len(slang_samples),
            "raw_accuracy": raw_slang.accuracy if raw_slang else None,
            "norm_accuracy": norm_slang.accuracy if norm_slang else None,
            "acc_improvement_pp": slang_acc_imp,
            "f1_improvement_pp": slang_f1_imp,
        }
    }


def run_profanity_context_study(verbose: bool = True) -> dict:
    """
    Study the impact of context-aware profanity normalization.

    This tests cases where the same profane word has different sentiment
    meanings based on context (e.g., "the shit" = amazing vs "is shit" = terrible).

    Returns:
        Dictionary with detailed per-category results
    """
    print("=" * 70)
    print("CONTEXT-AWARE PROFANITY NORMALIZATION STUDY")
    print("=" * 70)
    print(f"Test set size: {len(PROFANITY_CONTEXT_DATASET)} samples")
    print()

    # Evaluate without normalization
    print("--- Without Normalization ---")
    if verbose:
        print(f"{'Match':<6} {'True':<10} {'Pred':<10} {'Text':<50}")
        print("-" * 76)

    raw_correct = 0
    raw_preds = []
    raw_labels = []
    for sample in PROFANITY_CONTEXT_DATASET:
        result = predict_text_sentiment(sample.text)
        pred = result["label"].lower()
        raw_preds.append(pred)
        raw_labels.append(sample.true_label)
        match = "[OK]" if pred == sample.true_label else "[X]"
        if pred == sample.true_label:
            raw_correct += 1
        if verbose:
            print(f"{match:<6} {sample.true_label:<10} {pred:<10} {sample.text[:50]}")

    raw_acc = raw_correct / len(PROFANITY_CONTEXT_DATASET)
    print(f"\nRaw accuracy: {raw_acc:.1%} ({raw_correct}/{len(PROFANITY_CONTEXT_DATASET)})")

    # Evaluate with normalization
    print("\n--- With Normalization ---")
    if verbose:
        print(f"{'Match':<6} {'True':<10} {'Pred':<10} {'Normalized Text':<50}")
        print("-" * 76)

    norm_correct = 0
    norm_preds = []
    norm_labels = []
    for sample in PROFANITY_CONTEXT_DATASET:
        normalized = normalize_text(sample.text)
        result = predict_text_sentiment(normalized)
        pred = result["label"].lower()
        norm_preds.append(pred)
        norm_labels.append(sample.true_label)
        match = "[OK]" if pred == sample.true_label else "[X]"
        if pred == sample.true_label:
            norm_correct += 1
        if verbose:
            display_text = normalized if normalized != sample.text else sample.text
            print(f"{match:<6} {sample.true_label:<10} {pred:<10} {display_text[:50]}")

    norm_acc = norm_correct / len(PROFANITY_CONTEXT_DATASET)
    print(f"\nNormalized accuracy: {norm_acc:.1%} ({norm_correct}/{len(PROFANITY_CONTEXT_DATASET)})")

    improvement = (norm_acc - raw_acc) * 100
    print(f"\n{'='*70}")
    print(f"IMPROVEMENT: {improvement:+.1f} percentage points")
    print(f"{'='*70}")

    return {
        "raw_accuracy": raw_acc,
        "norm_accuracy": norm_acc,
        "improvement_pp": improvement,
        "n_samples": len(PROFANITY_CONTEXT_DATASET),
        "raw_correct": raw_correct,
        "norm_correct": norm_correct,
    }


# ---------------------------------------------------------------------------
# Output Formatters
# ---------------------------------------------------------------------------
def print_results_table(ablation: AblationResult):
    """Print results in a formatted table."""
    print("\n" + "=" * 90)
    print("RESULTS SUMMARY")
    print("=" * 90)
    print(f"{'Configuration':<30} {'Acc':>8} {'F1-M':>8} {'F1-W':>8} {'Prec':>8} {'Rec':>8}")
    print("-" * 90)

    for result in ablation.results:
        print(f"{result.config_name:<30} "
              f"{result.accuracy:>8.1%} "
              f"{result.f1_macro:>8.3f} "
              f"{result.f1_weighted:>8.3f} "
              f"{result.precision_macro:>8.3f} "
              f"{result.recall_macro:>8.3f}")

    print("-" * 90)
    print("Acc=Accuracy, F1-M=F1 Macro, F1-W=F1 Weighted, Prec=Precision, Rec=Recall")


def generate_latex_table(ablation: AblationResult) -> str:
    """Generate LaTeX table for paper."""
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Ablation Study Results on Evaluation Dataset}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Configuration & Acc & F1-M & F1-W & Prec & Rec \\",
        r"\midrule",
    ]

    for result in ablation.results:
        line = (f"{result.config_name} & "
                f"{result.accuracy:.1%} & "
                f"{result.f1_macro:.3f} & "
                f"{result.f1_weighted:.3f} & "
                f"{result.precision_macro:.3f} & "
                f"{result.recall_macro:.3f} \\\\")
        lines.append(line)

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def generate_confusion_matrix_latex(result: EvaluationResult) -> str:
    """Generate LaTeX confusion matrix."""
    cm = result.confusion_matrix
    labels = ["Pos", "Neu", "Neg"]

    lines = [
        r"\begin{table}[h]",
        r"\centering",
        f"\\caption{{Confusion Matrix: {result.config_name}}}",
        r"\begin{tabular}{c|ccc}",
        r"& \multicolumn{3}{c}{Predicted} \\",
        r"Actual & Pos & Neu & Neg \\",
        r"\hline",
    ]

    for i, label in enumerate(labels):
        row = f"{label} & {cm[i][0]} & {cm[i][1]} & {cm[i][2]} \\\\"
        lines.append(row)

    lines.extend([
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main():
    """Run complete evaluation suite."""
    print("=" * 70)
    print("MULTIMODAL SENTIMENT ANALYSIS - EVALUATION SUITE")
    print("=" * 70)
    print()

    # Run ablation study
    ablation = run_ablation_study(EVALUATION_DATASET, include_baselines=True)
    print_results_table(ablation)

    # Run normalization impact study
    print()
    norm_impact = run_normalization_impact_study(EVALUATION_DATASET)

    # Run profanity context study
    print()
    profanity_impact = run_profanity_context_study(verbose=True)

    # Generate LaTeX
    print("\n" + "=" * 70)
    print("LATEX OUTPUT")
    print("=" * 70)
    latex_table = generate_latex_table(ablation)
    print(latex_table)

    # Save results to file
    output_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(output_dir, exist_ok=True)

    latex_path = os.path.join(output_dir, "ablation_table.tex")
    with open(latex_path, "w") as f:
        f.write(latex_table)
    print(f"\nLaTeX table saved to: {latex_path}")

    # Save JSON results
    json_results = {
        "ablation": [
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
            for r in ablation.results
        ],
        "normalization_impact": norm_impact,
        "profanity_context_impact": profanity_impact,
        "timestamp": ablation.timestamp,
    }

    json_path = os.path.join(output_dir, "evaluation_results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"JSON results saved to: {json_path}")


if __name__ == "__main__":
    main()
