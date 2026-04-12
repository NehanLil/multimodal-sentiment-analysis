"""
Benchmark Dataset Loaders
=========================
Provides loaders for standard benchmarks and curated multimodal datasets.

Supported Benchmarks:
- TweetEval Sentiment: 3-class sentiment from tweets (matches model training)
- Multimodal Dataset: Curated samples with text + image + audio

Run with: python -m evaluation.benchmark_loader
"""

import os
import sys
from typing import List, Optional

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from evaluation.eval_benchmark import EvaluationSample


# ---------------------------------------------------------------------------
# TweetEval Sentiment Dataset
# ---------------------------------------------------------------------------
TWEETEVAL_LABEL_MAP = {
    0: "negative",
    1: "neutral",
    2: "positive",
}


def load_tweeteval_dataset(
    split: str = "test",
    limit: Optional[int] = None,
    verbose: bool = False,
) -> List[EvaluationSample]:
    """
    Load TweetEval sentiment dataset from HuggingFace.

    The model (cardiffnlp/twitter-roberta-base-sentiment-latest) was trained
    on this dataset, making it the ideal benchmark for fair comparison.

    Dataset info:
    - Train: 45,615 samples
    - Validation: 2,000 samples
    - Test: 12,284 samples
    - Labels: 0=negative, 1=neutral, 2=positive

    Args:
        split: Dataset split ("train", "validation", "test")
        limit: Maximum samples to load (None for all)
        verbose: Print loading progress

    Returns:
        List of EvaluationSample objects
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError(
            "datasets package required. Install with: pip install datasets"
        )

    if verbose:
        print(f"[BenchmarkLoader] Loading TweetEval sentiment ({split})...")

    # Load from HuggingFace
    dataset = load_dataset("tweet_eval", "sentiment", split=split)

    samples = []
    for i, item in enumerate(dataset):
        if limit and i >= limit:
            break

        text = item["text"]
        label = TWEETEVAL_LABEL_MAP[item["label"]]

        samples.append(EvaluationSample(
            text=text,
            true_label=label,
            sample_id=f"tweeteval_{split}_{i}",
        ))

    if verbose:
        print(f"[BenchmarkLoader] Loaded {len(samples)} samples")
        # Show label distribution
        label_counts = {}
        for s in samples:
            label_counts[s.true_label] = label_counts.get(s.true_label, 0) + 1
        print(f"[BenchmarkLoader] Distribution: {label_counts}")

    return samples


def get_tweeteval_info() -> dict:
    """Get information about TweetEval dataset without loading it."""
    return {
        "name": "TweetEval Sentiment",
        "source": "HuggingFace: tweet_eval/sentiment",
        "paper": "TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification",
        "labels": ["negative", "neutral", "positive"],
        "splits": {
            "train": 45615,
            "validation": 2000,
            "test": 12284,
        },
        "model_trained_on": True,  # cardiffnlp model was trained on this
    }


# ---------------------------------------------------------------------------
# Multimodal Dataset Loader
# ---------------------------------------------------------------------------
def load_multimodal_dataset(verbose: bool = False) -> List[EvaluationSample]:
    """
    Load curated multimodal evaluation dataset.

    This dataset combines:
    - Text samples with known sentiment labels
    - Images from test_media/
    - Audio from test_media/audio/

    Returns:
        List of EvaluationSample with image_path and audio_path populated
    """
    # Import here to avoid circular imports
    from evaluation.multimodal_samples import MULTIMODAL_DATASET

    if verbose:
        print(f"[BenchmarkLoader] Loading multimodal dataset...")
        print(f"[BenchmarkLoader] Loaded {len(MULTIMODAL_DATASET)} samples")

        # Count modality availability
        has_image = sum(1 for s in MULTIMODAL_DATASET if s.image_path)
        has_audio = sum(1 for s in MULTIMODAL_DATASET if s.audio_path)
        print(f"[BenchmarkLoader] With images: {has_image}, With audio: {has_audio}")

    return MULTIMODAL_DATASET


# ---------------------------------------------------------------------------
# Combined Loader
# ---------------------------------------------------------------------------
def load_dataset_by_name(
    name: str,
    split: str = "test",
    limit: Optional[int] = None,
    verbose: bool = False,
) -> List[EvaluationSample]:
    """
    Load dataset by name.

    Args:
        name: Dataset name ("tweeteval", "multimodal", "evaluation", "profanity")
        split: Split for benchmark datasets
        limit: Maximum samples
        verbose: Print progress

    Returns:
        List of EvaluationSample
    """
    name = name.lower()

    if name == "tweeteval":
        return load_tweeteval_dataset(split, limit, verbose)
    elif name == "multimodal":
        return load_multimodal_dataset(verbose)
    elif name == "evaluation":
        from evaluation.eval_benchmark import EVALUATION_DATASET
        return EVALUATION_DATASET[:limit] if limit else EVALUATION_DATASET
    elif name == "profanity":
        from evaluation.eval_benchmark import PROFANITY_CONTEXT_DATASET
        return PROFANITY_CONTEXT_DATASET[:limit] if limit else PROFANITY_CONTEXT_DATASET
    else:
        raise ValueError(f"Unknown dataset: {name}. Options: tweeteval, multimodal, evaluation, profanity")


# ---------------------------------------------------------------------------
# Main (Test Loading)
# ---------------------------------------------------------------------------
def main():
    """Test dataset loading."""
    print("=" * 70)
    print("BENCHMARK DATASET LOADER TEST")
    print("=" * 70)

    # Test TweetEval loading (small sample)
    print("\n1. Testing TweetEval (first 100 samples)...")
    try:
        samples = load_tweeteval_dataset(split="test", limit=100, verbose=True)
        print(f"   First sample: {samples[0].text[:60]}...")
        print(f"   Label: {samples[0].true_label}")
    except ImportError as e:
        print(f"   Skipped: {e}")

    # Test multimodal loading
    print("\n2. Testing Multimodal Dataset...")
    try:
        samples = load_multimodal_dataset(verbose=True)
        if samples:
            print(f"   First sample: {samples[0].text[:60]}...")
            print(f"   Image: {samples[0].image_path}")
            print(f"   Audio: {samples[0].audio_path}")
    except ImportError as e:
        print(f"   Skipped: {e}")

    # Dataset info
    print("\n3. TweetEval Info:")
    info = get_tweeteval_info()
    for k, v in info.items():
        print(f"   {k}: {v}")


if __name__ == "__main__":
    main()
