"""
Generate Figure Data for Paper
==============================
Runs evaluations and saves results in formats expected by generate_paper_figures.py

Generates:
- results/tweeteval_benchmark.json
- results/unimodal_baselines.json
- results/audio_reliability.json

Run with: python -m evaluation.generate_figure_data
"""

import json
import os
import sys
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_tweeteval_benchmark(limit=None, verbose=True):
    """Run TweetEval benchmark and save results."""
    from evaluation.benchmark_loader import load_tweeteval_dataset
    from evaluation.eval_benchmark import _compute_metrics, compute_all_cis
    from src.text_sentiment import predict_sentiment
    from src.baseline_models import predict_sentiment_vader, predict_sentiment_textblob
    from src.normalizer import normalize_text
    import numpy as np

    if verbose:
        print("=" * 70)
        print("TWEETEVAL BENCHMARK EVALUATION")
        print("=" * 70)

    # Load dataset
    if verbose:
        print("Loading TweetEval test set...")
    dataset = load_tweeteval_dataset(split="test", limit=limit, verbose=verbose)
    y_true = [s.true_label for s in dataset]

    results = []
    all_preds = {}

    # VADER
    if verbose:
        print("Evaluating VADER...")
    preds = []
    for s in dataset:
        from src.baseline_models import predict_sentiment_vader
        result = predict_sentiment_vader(s.text)
        preds.append(result["label"].lower())
    metric = _compute_metrics("VADER", y_true, preds)
    results.append({"model": "VADER", "accuracy": metric.accuracy, "f1_macro": metric.f1_macro})
    all_preds["VADER"] = preds

    # TextBlob
    if verbose:
        print("Evaluating TextBlob...")
    preds = []
    for s in dataset:
        from src.baseline_models import predict_sentiment_textblob
        result = predict_sentiment_textblob(s.text)
        preds.append(result["label"].lower())
    metric = _compute_metrics("TextBlob", y_true, preds)
    results.append({"model": "TextBlob", "accuracy": metric.accuracy, "f1_macro": metric.f1_macro})
    all_preds["TextBlob"] = preds

    # RoBERTa raw
    if verbose:
        print("Evaluating RoBERTa (raw)...")
    preds = []
    for i, s in enumerate(dataset):
        if verbose and i % 1000 == 0:
            print(f"  Progress: {i}/{len(dataset)}")
        result = predict_sentiment(s.text)
        preds.append(result["label"].lower())
    metric = _compute_metrics("RoBERTa (Ours)", y_true, preds)
    results.append({"model": "RoBERTa (Ours)", "accuracy": metric.accuracy, "f1_macro": metric.f1_macro})
    all_preds["RoBERTa (Ours)"] = preds

    # RoBERTa + Norm
    if verbose:
        print("Evaluating RoBERTa + Norm...")
    preds = []
    for i, s in enumerate(dataset):
        if verbose and i % 1000 == 0:
            print(f"  Progress: {i}/{len(dataset)}")
        text = normalize_text(s.text)
        result = predict_sentiment(text)
        preds.append(result["label"].lower())
    metric = _compute_metrics("RoBERTa + Norm", y_true, preds)
    results.append({"model": "RoBERTa + Norm", "accuracy": metric.accuracy, "f1_macro": metric.f1_macro})
    all_preds["RoBERTa + Norm"] = preds

    # Compute confusion matrix for RoBERTa raw
    from sklearn.metrics import confusion_matrix
    labels = ["positive", "neutral", "negative"]
    cm = confusion_matrix(y_true, all_preds["RoBERTa (Ours)"], labels=labels)

    # Normalization comparison
    roberta_raw_correct = sum(1 for t, p in zip(y_true, all_preds["RoBERTa (Ours)"]) if t == p)
    roberta_norm_correct = sum(1 for t, p in zip(y_true, all_preds["RoBERTa + Norm"]) if t == p)

    output = {
        "timestamp": datetime.now().isoformat(),
        "n_samples": len(dataset),
        "results": results,
        "confusion_matrix": cm.tolist(),
        "confusion_labels": labels,
        "normalization_comparison": {
            "raw_accuracy": roberta_raw_correct / len(dataset),
            "norm_accuracy": roberta_norm_correct / len(dataset),
        }
    }

    path = os.path.join(RESULTS_DIR, "tweeteval_benchmark.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)

    if verbose:
        print(f"\nSaved: {path}")
        for r in results:
            print(f"  {r['model']}: {r['accuracy']*100:.1f}% accuracy")

    return output


def run_unimodal_baselines(verbose=True):
    """Run unimodal baseline evaluation on multimodal dataset."""
    from evaluation.multimodal_ablation import evaluate_multimodal
    from evaluation.multimodal_samples import MULTIMODAL_DATASET

    if verbose:
        print("\n" + "=" * 70)
        print("UNIMODAL BASELINE EVALUATION")
        print("=" * 70)

    results = []

    # Text only
    if verbose:
        print("Evaluating Text Only...")
    text_result = evaluate_multimodal(
        MULTIMODAL_DATASET,
        modalities=["text"],
        verbose=False,
    )
    results.append({
        "modality": "Text Only",
        "accuracy": text_result.accuracy,
        "f1_macro": text_result.f1_macro,
    })
    if verbose:
        print(f"  Text Only: {text_result.accuracy*100:.1f}%")

    # Audio only
    if verbose:
        print("Evaluating Audio Only...")
    audio_result = evaluate_multimodal(
        MULTIMODAL_DATASET,
        modalities=["audio"],
        verbose=False,
    )
    results.append({
        "modality": "Audio Only",
        "accuracy": audio_result.accuracy,
        "f1_macro": audio_result.f1_macro,
    })
    if verbose:
        print(f"  Audio Only: {audio_result.accuracy*100:.1f}%")

    # Image only
    if verbose:
        print("Evaluating Image Only...")
    image_result = evaluate_multimodal(
        MULTIMODAL_DATASET,
        modalities=["image"],
        verbose=False,
    )
    results.append({
        "modality": "Image Only",
        "accuracy": image_result.accuracy,
        "f1_macro": image_result.f1_macro,
    })
    if verbose:
        print(f"  Image Only: {image_result.accuracy*100:.1f}%")

    output = {
        "timestamp": datetime.now().isoformat(),
        "n_samples": len(MULTIMODAL_DATASET),
        "results": results,
    }

    path = os.path.join(RESULTS_DIR, "unimodal_baselines.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)

    if verbose:
        print(f"\nSaved: {path}")

    return output


def run_audio_reliability(verbose=True):
    """Compute audio reliability metrics for all audio samples."""
    from evaluation.multimodal_samples import MULTIMODAL_DATASET
    from src.audio_sentiment import predict_audio_sentiment
    import math

    if verbose:
        print("\n" + "=" * 70)
        print("AUDIO RELIABILITY EVALUATION")
        print("=" * 70)

    samples = []

    # Get unique audio files
    audio_files = {}
    for sample in MULTIMODAL_DATASET:
        if sample.audio_path and os.path.exists(sample.audio_path):
            audio_files[sample.audio_path] = sample

    if verbose:
        print(f"Found {len(audio_files)} unique audio files")

    for audio_path, sample in audio_files.items():
        try:
            result = predict_audio_sentiment(audio_path)

            # Get filename for display
            name = os.path.basename(audio_path)
            is_tts = "tts" in name.lower() or any(x in name.lower() for x in ["happy_", "angry_", "sad_", "fearful_", "neutral_", "surprised_"])

            samples.append({
                "name": name.replace(".wav", "").replace(".mp3", "").replace("_", " ").title(),
                "path": audio_path,
                "is_tts": is_tts,
                "entropy": result.get("emotion_entropy", 0),
                "reliability": result.get("reliability_score", 0),
                "reliable_flag": result.get("reliable", True),
                "predicted_label": result.get("label", ""),
                "confidence": result.get("score", 0),
            })

            if verbose:
                print(f"  {name}: entropy={result.get('emotion_entropy', 0):.2f}, reliability={result.get('reliability_score', 0):.2f}")

        except Exception as e:
            if verbose:
                print(f"  Error processing {audio_path}: {e}")

    # Sort: TTS first, then Real
    samples.sort(key=lambda x: (not x["is_tts"], x["name"]))

    output = {
        "timestamp": datetime.now().isoformat(),
        "n_samples": len(samples),
        "samples": samples,
    }

    path = os.path.join(RESULTS_DIR, "audio_reliability.json")
    with open(path, "w") as f:
        json.dump(output, f, indent=2)

    if verbose:
        print(f"\nSaved: {path}")

    return output


def main():
    """Run all evaluations."""
    print("=" * 70)
    print("GENERATING FIGURE DATA FOR PAPER")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Output directory: {RESULTS_DIR}")
    print()

    # Check dependencies
    try:
        import datasets
        has_datasets = True
    except ImportError:
        has_datasets = False
        print("WARNING: 'datasets' package not installed.")
        print("         Install with: pip install datasets")
        print("         TweetEval benchmark will be skipped.\n")

    # 1. TweetEval benchmark (takes the longest)
    if has_datasets:
        print("\n[1/3] Running TweetEval benchmark (this may take 10-20 minutes)...")
        try:
            run_tweeteval_benchmark(limit=None, verbose=True)
        except Exception as e:
            print(f"ERROR: TweetEval failed: {e}")
    else:
        print("\n[1/3] Skipping TweetEval (datasets package not installed)")

    # 2. Unimodal baselines
    print("\n[2/3] Running unimodal baselines...")
    try:
        run_unimodal_baselines(verbose=True)
    except Exception as e:
        print(f"ERROR: Unimodal baselines failed: {e}")

    # 3. Audio reliability
    print("\n[3/3] Running audio reliability analysis...")
    try:
        run_audio_reliability(verbose=True)
    except Exception as e:
        print(f"ERROR: Audio reliability failed: {e}")

    print("\n" + "=" * 70)
    print("COMPLETE")
    print("=" * 70)
    print(f"Results saved to: {RESULTS_DIR}")
    print("\nNow regenerate figures with:")
    print("  python paper/generate_paper_figures.py")


if __name__ == "__main__":
    main()
