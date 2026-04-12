"""
True Multimodal Ablation Evaluation
====================================
Evaluates sentiment analysis with actual multimodal inputs (text + image + audio).

This module tests fusion performance on real multimodal data, comparing:
- Text-only baselines
- Bimodal combinations (T+I, T+A)
- Trimodal fusion (T+I+A)
- Fixed vs Adaptive fusion strategies

Run with: python -m evaluation.multimodal_ablation
"""

import os
import sys
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from evaluation.eval_benchmark import (
    EvaluationSample,
    EvaluationResult,
    _compute_metrics,
    compute_bootstrap_ci,
    compute_all_cis,
)
from src.text_sentiment import predict_sentiment as predict_text
from src.image_sentiment import predict_image_sentiment
from src.audio_sentiment import predict_audio_sentiment
from src.fusion import (
    fuse_multimodal,
    FUSION_FIXED,
    FUSION_CONFIDENCE,
    FUSION_ENTROPY,
)
from src.normalizer import normalize_text


# ---------------------------------------------------------------------------
# Extended Result Class
# ---------------------------------------------------------------------------
@dataclass
class MultimodalEvaluationResult(EvaluationResult):
    """Extended result with multimodal-specific info."""
    modalities_used: List[str] = field(default_factory=list)
    fusion_strategy: Optional[str] = None
    confidence_intervals: Optional[dict] = None
    samples_with_image: int = 0
    samples_with_audio: int = 0


# ---------------------------------------------------------------------------
# Core Evaluation Function
# ---------------------------------------------------------------------------
def evaluate_multimodal(
    dataset: List[EvaluationSample],
    modalities: List[str] = None,
    fusion_strategy: str = FUSION_CONFIDENCE,
    use_normalization: bool = True,
    compute_cis: bool = False,
    min_modality_confidence: float = 0.0,
    base_text_weight: float = None,
    base_image_weight: float = None,
    base_audio_weight: float = None,
    verbose: bool = False,
) -> MultimodalEvaluationResult:
    """
    Evaluate sentiment with actual multimodal inputs.

    Args:
        dataset: List of EvaluationSample with text, image_path, audio_path
        modalities: Which modalities to use ["text", "image", "audio"]
        fusion_strategy: "fixed", "confidence", or "entropy"
        use_normalization: Apply text normalization
        compute_cis: Compute bootstrap confidence intervals
        min_modality_confidence: Skip modalities below this confidence (0.0-1.0)
        base_text_weight: Base weight for text (None = use default)
        base_image_weight: Base weight for image (None = use default)
        base_audio_weight: Base weight for audio (None = use default)
        verbose: Print per-sample predictions

    Returns:
        MultimodalEvaluationResult with all metrics
    """
    if modalities is None:
        modalities = ["text"]

    y_true = []
    y_pred = []
    samples_with_image = 0
    samples_with_audio = 0
    skipped_image = 0
    skipped_audio = 0

    for sample in dataset:
        text_scores = None
        image_scores = None
        audio_scores = None
        image_confidence = None
        audio_confidence = None

        # Text modality (always try to get text scores)
        if "text" in modalities:
            text = sample.text
            if use_normalization:
                text = normalize_text(text)
            try:
                result = predict_text(text)
                text_scores = result["scores"]
            except Exception as e:
                if verbose:
                    print(f"  [!] Text error: {e}")

        # Image modality
        if "image" in modalities and sample.image_path:
            if os.path.exists(sample.image_path):
                try:
                    img = Image.open(sample.image_path)
                    result = predict_image_sentiment(img)
                    image_scores = result["scores"]
                    image_confidence = result.get("caption_confidence", 0.5)
                    samples_with_image += 1
                except Exception as e:
                    if verbose:
                        print(f"  [!] Image error ({sample.image_path}): {e}")
            elif verbose:
                print(f"  [!] Image not found: {sample.image_path}")

        # Audio modality
        if "audio" in modalities and sample.audio_path:
            if os.path.exists(sample.audio_path):
                try:
                    result = predict_audio_sentiment(sample.audio_path)
                    audio_scores = result["scores"]
                    audio_confidence = result.get("reliability_score", 0.5)
                    samples_with_audio += 1
                except Exception as e:
                    if verbose:
                        print(f"  [!] Audio error ({sample.audio_path}): {e}")
            elif verbose:
                print(f"  [!] Audio not found: {sample.audio_path}")

        # Fuse available modalities
        if text_scores:
            # Only use fusion if we have multiple modalities
            if image_scores or audio_scores:
                # Build kwargs for fusion
                fusion_kwargs = {
                    "text_scores": text_scores,
                    "image_scores": image_scores,
                    "audio_scores": audio_scores,
                    "fusion_strategy": fusion_strategy,
                    "image_confidence": image_confidence,
                    "audio_confidence": audio_confidence,
                    "min_modality_confidence": min_modality_confidence,
                }
                # Add custom weights if specified
                if base_text_weight is not None:
                    fusion_kwargs["base_text_weight"] = base_text_weight
                if base_image_weight is not None:
                    fusion_kwargs["base_image_weight"] = base_image_weight
                if base_audio_weight is not None:
                    fusion_kwargs["base_audio_weight"] = base_audio_weight

                fused = fuse_multimodal(**fusion_kwargs)
                pred_label = fused["label"].lower()

                # Track skipped modalities
                if "skipped_modalities" in fused:
                    for skipped in fused["skipped_modalities"]:
                        if "image" in skipped:
                            skipped_image += 1
                        if "audio" in skipped:
                            skipped_audio += 1
            else:
                # Text only, no fusion needed
                pred_label = max(text_scores, key=text_scores.get).lower()
        elif image_scores and not audio_scores:
            # Image only (unimodal baseline)
            pred_label = max(image_scores, key=image_scores.get).lower()
        elif audio_scores and not image_scores:
            # Audio only (unimodal baseline)
            pred_label = max(audio_scores, key=audio_scores.get).lower()
        elif image_scores and audio_scores:
            # Image + Audio without text (unusual but handle it)
            # Simple average
            all_labels = set(image_scores.keys()) | set(audio_scores.keys())
            combined = {l: (image_scores.get(l, 0) + audio_scores.get(l, 0)) / 2 for l in all_labels}
            pred_label = max(combined, key=combined.get).lower()
        else:
            # No modality available - fallback
            pred_label = "neutral"

        y_true.append(sample.true_label)
        y_pred.append(pred_label)

        if verbose:
            match = "[OK]" if sample.true_label == pred_label else "[X]"
            modal_str = ""
            if text_scores:
                modal_str += "T"
            if image_scores:
                modal_str += "I" if not modal_str else "+I"
            if audio_scores:
                modal_str += "A" if not modal_str else "+A"
            if not modal_str:
                modal_str = "?"
            print(f"{match} [{modal_str}] {sample.true_label:8s} -> {pred_label:8s} | {sample.text[:40]}...")

    # Build config name
    if len(modalities) == 1:
        config_name = modalities[0].title()
    else:
        config_name = "+".join(m.title() for m in modalities)
        strategy_short = {"fixed": "Fix", "confidence": "Conf", "entropy": "Ent"}.get(
            fusion_strategy, fusion_strategy[:3]
        )
        config_name += f" ({strategy_short})"

    # Compute base metrics
    base_result = _compute_metrics(config_name, y_true, y_pred)

    # Compute CIs if requested
    cis = None
    if compute_cis and len(y_true) >= 10:
        cis = compute_all_cis(y_true, y_pred, n_bootstrap=1000)

    return MultimodalEvaluationResult(
        config_name=base_result.config_name,
        accuracy=base_result.accuracy,
        f1_macro=base_result.f1_macro,
        f1_weighted=base_result.f1_weighted,
        precision_macro=base_result.precision_macro,
        recall_macro=base_result.recall_macro,
        per_class_f1=base_result.per_class_f1,
        confusion_matrix=base_result.confusion_matrix,
        n_samples=base_result.n_samples,
        predictions=y_pred,
        true_labels=y_true,
        modalities_used=modalities,
        fusion_strategy=fusion_strategy if len(modalities) > 1 else None,
        confidence_intervals=cis,
        samples_with_image=samples_with_image,
        samples_with_audio=samples_with_audio,
    )


# ---------------------------------------------------------------------------
# Ablation Study Runner
# ---------------------------------------------------------------------------
ABLATION_CONFIGS = [
    # ==========================================================================
    # UNIMODAL BASELINES
    # ==========================================================================
    {"modalities": ["text"], "fusion": None, "name": "Text Only"},
    {"modalities": ["image"], "fusion": None, "name": "Image Only"},
    {"modalities": ["audio"], "fusion": None, "name": "Audio Only"},

    # ==========================================================================
    # BIMODAL - Text + Image (using consistent 0.7/0.3 base weights for fair comparison)
    # ==========================================================================
    {"modalities": ["text", "image"], "fusion": FUSION_FIXED, "name": "T+I Fixed (0.7/0.3)",
     "text_weight": 0.7, "image_weight": 0.3},
    {"modalities": ["text", "image"], "fusion": FUSION_CONFIDENCE, "name": "T+I Adaptive (0.7/0.3)",
     "text_weight": 0.7, "image_weight": 0.3},
    {"modalities": ["text", "image"], "fusion": FUSION_CONFIDENCE, "name": "T+I Adaptive (0.8/0.2)",
     "text_weight": 0.8, "image_weight": 0.2},

    # ==========================================================================
    # BIMODAL - Text + Audio
    # ==========================================================================
    {"modalities": ["text", "audio"], "fusion": FUSION_FIXED, "name": "T+A Fixed (0.7/0.3)",
     "text_weight": 0.7, "audio_weight": 0.3},
    {"modalities": ["text", "audio"], "fusion": FUSION_CONFIDENCE, "name": "T+A Adaptive (0.7/0.3)",
     "text_weight": 0.7, "audio_weight": 0.3},

    # ==========================================================================
    # TRIMODAL - All three modalities
    # ==========================================================================
    {"modalities": ["text", "image", "audio"], "fusion": FUSION_FIXED, "name": "Full Fixed"},
    {"modalities": ["text", "image", "audio"], "fusion": FUSION_CONFIDENCE, "name": "Full Adaptive"},
    {"modalities": ["text", "image", "audio"], "fusion": FUSION_ENTROPY, "name": "Full Entropy"},

    # ==========================================================================
    # TRIMODAL with confidence filtering (skip unreliable modalities)
    # ==========================================================================
    {"modalities": ["text", "image", "audio"], "fusion": FUSION_CONFIDENCE, "name": "Full (Filter 0.7)", "min_conf": 0.70},
    {"modalities": ["text", "image", "audio"], "fusion": FUSION_CONFIDENCE, "name": "Full (Filter 0.9)", "min_conf": 0.90},
]


def run_multimodal_ablation(
    dataset: List[EvaluationSample] = None,
    configs: List[dict] = None,
    use_normalization: bool = True,
    compute_cis: bool = True,
    min_modality_confidence: float = 0.0,
    verbose: bool = True,
) -> Dict[str, MultimodalEvaluationResult]:
    """
    Run complete multimodal ablation study.

    Args:
        dataset: Multimodal samples (defaults to MULTIMODAL_DATASET)
        configs: Ablation configurations (defaults to ABLATION_CONFIGS)
        use_normalization: Apply text normalization
        compute_cis: Compute confidence intervals
        min_modality_confidence: Default confidence threshold (configs can override)
        verbose: Print progress
        verbose: Print progress

    Returns:
        Dictionary mapping config name to results
    """
    if dataset is None:
        from evaluation.multimodal_samples import MULTIMODAL_DATASET
        dataset = MULTIMODAL_DATASET

    if configs is None:
        configs = ABLATION_CONFIGS

    if verbose:
        print("=" * 70)
        print("MULTIMODAL ABLATION STUDY")
        print("=" * 70)
        print(f"Dataset size: {len(dataset)} samples")
        print(f"Configurations: {len(configs)}")
        print()

    results = {}

    for cfg in configs:
        name = cfg["name"]
        if verbose:
            print(f"Evaluating: {name}...", end=" ", flush=True)

        # Get min_confidence from config or use default
        cfg_min_conf = cfg.get("min_conf", min_modality_confidence)

        result = evaluate_multimodal(
            dataset=dataset,
            modalities=cfg["modalities"],
            fusion_strategy=cfg.get("fusion", FUSION_CONFIDENCE),
            use_normalization=use_normalization,
            compute_cis=compute_cis,
            min_modality_confidence=cfg_min_conf,
            base_text_weight=cfg.get("text_weight"),
            base_image_weight=cfg.get("image_weight"),
            base_audio_weight=cfg.get("audio_weight"),
            verbose=False,
        )

        results[name] = result

        if verbose:
            print(f"Acc={result.accuracy:.1%}, F1={result.f1_macro:.3f}")
            if result.samples_with_image or result.samples_with_audio:
                print(f"         (Images: {result.samples_with_image}, Audio: {result.samples_with_audio})")

    return results


# ---------------------------------------------------------------------------
# Results Formatting
# ---------------------------------------------------------------------------
def print_ablation_results(results: Dict[str, MultimodalEvaluationResult]):
    """Print ablation results table."""
    print("\n" + "=" * 90)
    print("MULTIMODAL ABLATION RESULTS")
    print("=" * 90)
    print(f"{'Configuration':<25} {'Acc':>10} {'F1-M':>8} {'Prec':>8} {'Rec':>8} {'n':>6}")
    print("-" * 90)

    for name, result in results.items():
        acc_str = f"{result.accuracy:.1%}"
        if result.confidence_intervals and "accuracy" in result.confidence_intervals:
            _, lo, hi = result.confidence_intervals["accuracy"]
            acc_str = f"{result.accuracy:.1%} ({lo:.1%}-{hi:.1%})"

        print(f"{name:<25} {acc_str:>10} {result.f1_macro:>8.3f} "
              f"{result.precision_macro:>8.3f} {result.recall_macro:>8.3f} "
              f"{result.n_samples:>6}")

    print("-" * 90)


def generate_ablation_latex(
    results: Dict[str, MultimodalEvaluationResult],
    caption: str = "Multimodal Ablation Results",
    label: str = "tab:multimodal-ablation",
) -> str:
    """Generate LaTeX table for multimodal ablation."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Configuration & Accuracy (95\% CI) & F1 & Precision & Recall \\",
        r"\midrule",
    ]

    for name, result in results.items():
        if result.confidence_intervals and "accuracy" in result.confidence_intervals:
            est, lo, hi = result.confidence_intervals["accuracy"]
            acc_str = f"{est*100:.1f} ({lo*100:.1f}--{hi*100:.1f})"
        else:
            acc_str = f"{result.accuracy*100:.1f}"

        lines.append(
            f"{name} & {acc_str} & {result.f1_macro:.3f} & "
            f"{result.precision_macro:.3f} & {result.recall_macro:.3f} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines)


def save_ablation_results(
    results: Dict[str, MultimodalEvaluationResult],
    output_dir: str = None,
):
    """Save ablation results to JSON and LaTeX files."""
    import json
    from datetime import datetime

    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(__file__), "..", "results")

    os.makedirs(output_dir, exist_ok=True)

    # Convert to JSON-serializable format
    json_results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "n_configs": len(results),
        },
        "results": []
    }

    for name, result in results.items():
        entry = {
            "config": name,
            "modalities": result.modalities_used,
            "fusion_strategy": result.fusion_strategy,
            "accuracy": result.accuracy,
            "f1_macro": result.f1_macro,
            "f1_weighted": result.f1_weighted,
            "precision": result.precision_macro,
            "recall": result.recall_macro,
            "n_samples": result.n_samples,
            "samples_with_image": result.samples_with_image,
            "samples_with_audio": result.samples_with_audio,
        }

        if result.confidence_intervals:
            entry["confidence_intervals"] = {
                k: {"estimate": v[0], "ci_lower": v[1], "ci_upper": v[2]}
                for k, v in result.confidence_intervals.items()
            }

        json_results["results"].append(entry)

    # Save JSON
    json_path = os.path.join(output_dir, "multimodal_ablation_results.json")
    with open(json_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"JSON saved to: {json_path}")

    # Save LaTeX
    latex = generate_ablation_latex(results)
    latex_path = os.path.join(output_dir, "multimodal_ablation_table.tex")
    with open(latex_path, "w") as f:
        f.write(latex)
    print(f"LaTeX saved to: {latex_path}")


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------
def main():
    """Run multimodal ablation study."""
    from evaluation.multimodal_samples import MULTIMODAL_DATASET, get_dataset_stats, verify_paths

    # Verify dataset
    print("=" * 70)
    print("MULTIMODAL ABLATION STUDY")
    print("=" * 70)

    print("\nDataset Statistics:")
    stats = get_dataset_stats()
    print(f"  Total samples: {stats['total_samples']}")
    print(f"  Labels: {stats['label_distribution']}")
    print(f"  With both modalities: {stats['with_both']}")

    print("\nVerifying media paths...")
    missing = verify_paths()
    if missing:
        print(f"  WARNING: {len(missing)} files missing!")
        for m in missing[:3]:
            print(f"    - {m}")
    else:
        print("  All paths OK!")

    print("\n" + "-" * 70)
    print("Running ablation study...")
    print("-" * 70)

    # Run ablation
    results = run_multimodal_ablation(
        dataset=MULTIMODAL_DATASET,
        compute_cis=True,
        verbose=True,
    )

    # Print results
    print_ablation_results(results)

    # Save results
    print("\nSaving results...")
    save_ablation_results(results)

    # Print LaTeX
    print("\n" + "=" * 70)
    print("LATEX TABLE")
    print("=" * 70)
    print(generate_ablation_latex(results))


if __name__ == "__main__":
    main()
