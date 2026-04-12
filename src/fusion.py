"""
Multimodal Fusion Module
=========================
Combines text-based and image-based predictions using a weighted average
(Late Fusion strategy).

How Late Fusion Works:
  ┌──────────────┐     ┌──────────────┐
  │  Text Model  │     │  Image Model │
  │  (RoBERTa)   │     │    (BLIP)    │
  └──────┬───────┘     └──────┬───────┘
         │                    │
         ▼                    ▼
    Text Scores          Image Scores
    P: 0.80              P: 0.60
    N: 0.10              N: 0.25
    U: 0.10              U: 0.15
         │                    │
         └──────┬─────────────┘
                │
          Weighted Average
          (text_weight=0.7, image_weight=0.3)
                │
                ▼
          Fused Scores
          P: 0.74  ← (0.80×0.7 + 0.60×0.3)
          N: 0.145 ← (0.10×0.7 + 0.25×0.3)
          U: 0.115 ← (0.10×0.7 + 0.15×0.3)

Why text gets higher weight (0.7):
  - Text is usually more informative for sentiment than images
  - The text model (RoBERTa) is specifically trained for sentiment
  - BLIP generates captions that are then analyzed by the text model

The weights are configurable so users can experiment with different balances.

WEIGHT CONFIGURATION REFERENCE
==============================
This table documents all weight configurations used in the project:

| Config Name          | Text  | Image | Audio | Used By                    |
|----------------------|-------|-------|-------|----------------------------|
| BIMODAL_DEFAULT      | 0.70  | 0.30  | -     | Bimodal fusion (T+I)       |
| TRIMODAL_DEFAULT     | 0.70  | 0.20  | 0.10  | App + paper defaults       |
| TRIMODAL_BALANCED    | 0.50  | 0.20  | 0.30  | Exploratory alternative    |

The repository now defaults to text-dominant trimodal weights so the runtime
behavior, evaluation defaults, and paper narrative stay aligned. The balanced
configuration is still available for exploratory work.
"""


# ---------------------------------------------------------------------------
# Default Weights (Bimodal: Text + Image)
# ---------------------------------------------------------------------------
DEFAULT_TEXT_WEIGHT = 0.7
DEFAULT_IMAGE_WEIGHT = 0.3

# ---------------------------------------------------------------------------
# Default Weights (Trimodal: Text + Image + Audio)
# Keep text dominant by default; image provides contextual support and audio
# starts with a smaller prior because it is the least reliable modality here.
# ---------------------------------------------------------------------------
DEFAULT_TEXT_WEIGHT_TRI = 0.7
DEFAULT_IMAGE_WEIGHT_TRI = 0.2
DEFAULT_AUDIO_WEIGHT_TRI = 0.1

# ---------------------------------------------------------------------------
# Alternate Balanced Weights (Trimodal: Text + Image + Audio)
# Kept for experimentation when the user wants audio to contribute more.
# ---------------------------------------------------------------------------
BALANCED_TEXT_WEIGHT_TRI = 0.5
BALANCED_IMAGE_WEIGHT_TRI = 0.2
BALANCED_AUDIO_WEIGHT_TRI = 0.3

# ---------------------------------------------------------------------------
# Weight Configuration Dictionary (for programmatic access)
# ---------------------------------------------------------------------------
WEIGHT_CONFIGS = {
    "bimodal_default": {
        "text": DEFAULT_TEXT_WEIGHT,
        "image": DEFAULT_IMAGE_WEIGHT,
        "audio": None,
    },
    "trimodal_balanced": {
        "text": BALANCED_TEXT_WEIGHT_TRI,
        "image": BALANCED_IMAGE_WEIGHT_TRI,
        "audio": BALANCED_AUDIO_WEIGHT_TRI,
    },
    "trimodal_default": {
        "text": DEFAULT_TEXT_WEIGHT_TRI,
        "image": DEFAULT_IMAGE_WEIGHT_TRI,
        "audio": DEFAULT_AUDIO_WEIGHT_TRI,
    },
}

# ---------------------------------------------------------------------------
# Fusion Strategy Enum
# ---------------------------------------------------------------------------
FUSION_FIXED = "fixed"           # Original fixed-weight fusion
FUSION_CONFIDENCE = "confidence"  # Confidence-weighted adaptive fusion
FUSION_ENTROPY = "entropy"        # Entropy-based adaptive fusion


# ---------------------------------------------------------------------------
# Fusion Functions
# ---------------------------------------------------------------------------
def fuse_sentiment(
    text_scores: dict,
    image_scores: dict,
    text_weight: float = DEFAULT_TEXT_WEIGHT,
    image_weight: float = DEFAULT_IMAGE_WEIGHT,
) -> dict:
    """
    Fuse text and image sentiment scores using weighted average.

    Args:
        text_scores:  Dict from text sentiment model
                      e.g. {"Negative": 0.1, "Neutral": 0.1, "Positive": 0.8}
        image_scores: Dict from BLIP image sentiment
                      e.g. {"Negative": 0.2, "Neutral": 0.2, "Positive": 0.6}
        text_weight:  Weight for text scores (default 0.7)
        image_weight: Weight for image scores (default 0.3)

    Returns:
        A dictionary with:
          - "label": The fused sentiment label
          - "score": Confidence of the fused label
          - "scores": Dict of fused scores for each label
          - "text_weight": The text weight used
          - "image_weight": The image weight used

    Example:
        >>> fused = fuse_sentiment(
        ...     {"Positive": 0.8, "Neutral": 0.1, "Negative": 0.1},
        ...     {"Positive": 0.6, "Neutral": 0.2, "Negative": 0.2}
        ... )
        >>> print(fused["label"])  # "Positive"
    """
    # Get all labels from both dictionaries
    all_labels = set(text_scores.keys()) | set(image_scores.keys())

    # Compute weighted average for each label
    fused_scores = {}
    for label in all_labels:
        t_score = text_scores.get(label, 0.0)
        i_score = image_scores.get(label, 0.0)
        fused_scores[label] = round(t_score * text_weight + i_score * image_weight, 4)

    # Normalize to sum to 1 (in case of floating-point drift)
    total = sum(fused_scores.values())
    if total > 0:
        for label in fused_scores:
            fused_scores[label] = round(fused_scores[label] / total, 4)

    # Find the best label
    best_label = max(fused_scores, key=fused_scores.get)
    best_score = fused_scores[best_label]

    return {
        "label": best_label,
        "score": best_score,
        "scores": fused_scores,
        "text_weight": text_weight,
        "image_weight": image_weight,
    }


def fuse_emotions(
    text_scores: dict,
    image_scores: dict,
    text_weight: float = DEFAULT_TEXT_WEIGHT,
    image_weight: float = DEFAULT_IMAGE_WEIGHT,
) -> dict:
    """
    Fuse text and image emotion scores using weighted average.

    Same logic as fuse_sentiment but for emotion labels
    (joy, sadness, anger, fear, surprise, disgust, neutral).

    Args:
        text_scores:  Dict from text emotion model
        image_scores: Dict from BLIP image emotion
        text_weight:  Weight for text scores (default 0.7)
        image_weight: Weight for image scores (default 0.3)

    Returns:
        Same structure as fuse_sentiment.
    """
    all_labels = set(text_scores.keys()) | set(image_scores.keys())

    fused_scores = {}
    for label in all_labels:
        t_score = text_scores.get(label, 0.0)
        i_score = image_scores.get(label, 0.0)
        fused_scores[label] = round(t_score * text_weight + i_score * image_weight, 4)

    total = sum(fused_scores.values())
    if total > 0:
        for label in fused_scores:
            fused_scores[label] = round(fused_scores[label] / total, 4)

    best_label = max(fused_scores, key=fused_scores.get)
    best_score = fused_scores[best_label]

    return {
        "label": best_label,
        "score": best_score,
        "scores": fused_scores,
        "text_weight": text_weight,
        "image_weight": image_weight,
    }


# ---------------------------------------------------------------------------
# Trimodal Fusion Functions (Text + Image + Audio)
# ---------------------------------------------------------------------------
# NOTE: These functions provide simple fixed-weight trimodal fusion.
# For advanced features (confidence filtering, adaptive strategies), use
# fuse_multimodal() instead, which is the recommended unified interface.
#
# Relationship:
#   - fuse_sentiment_trimodal / fuse_emotions_trimodal: Simple fixed-weight
#     fusion, used by app.py for interactive UI
#   - fuse_multimodal: Full-featured fusion with strategy selection,
#     confidence filtering, used by evaluation/multimodal_ablation.py
# ---------------------------------------------------------------------------
def fuse_sentiment_trimodal(
    text_scores: dict,
    image_scores: dict = None,
    audio_scores: dict = None,
    text_weight: float = DEFAULT_TEXT_WEIGHT_TRI,
    image_weight: float = DEFAULT_IMAGE_WEIGHT_TRI,
    audio_weight: float = DEFAULT_AUDIO_WEIGHT_TRI,
) -> dict:
    """
    Fuse text, image, and audio sentiment scores using weighted average.

    Supports any combination of modalities - only provided modalities are used
    and weights are renormalized accordingly.

    NOTE: For confidence filtering or adaptive fusion strategies, use
    fuse_multimodal() instead.

    Args:
        text_scores:  Dict from text sentiment model (required)
        image_scores: Dict from BLIP image sentiment (optional)
        audio_scores: Dict from audio sentiment (optional)
        text_weight:  Weight for text scores
        image_weight: Weight for image scores
        audio_weight: Weight for audio scores

    Returns:
        A dictionary with fused results and weight information.
    """
    # Collect available modalities
    modalities = [("text", text_scores, text_weight)]
    if image_scores is not None:
        modalities.append(("image", image_scores, image_weight))
    if audio_scores is not None:
        modalities.append(("audio", audio_scores, audio_weight))

    # Renormalize weights based on available modalities
    total_weight = sum(w for _, _, w in modalities)
    normalized_weights = [(name, scores, w / total_weight) for name, scores, w in modalities]

    # Get all labels
    all_labels = set()
    for _, scores, _ in normalized_weights:
        all_labels.update(scores.keys())

    # Compute weighted average
    fused_scores = {}
    for label in all_labels:
        fused_scores[label] = sum(
            scores.get(label, 0.0) * weight
            for _, scores, weight in normalized_weights
        )

    # Normalize to sum to 1
    total = sum(fused_scores.values())
    if total > 0:
        fused_scores = {k: round(v / total, 4) for k, v in fused_scores.items()}

    # Find best label
    best_label = max(fused_scores, key=fused_scores.get)
    best_score = fused_scores[best_label]

    # Build weight info
    weight_info = {name: round(w, 3) for name, _, w in normalized_weights}

    return {
        "label": best_label,
        "score": best_score,
        "scores": fused_scores,
        "weights": weight_info,
        "modalities_used": [name for name, _, _ in normalized_weights],
    }


def fuse_emotions_trimodal(
    text_scores: dict,
    image_scores: dict = None,
    audio_scores: dict = None,
    text_weight: float = DEFAULT_TEXT_WEIGHT_TRI,
    image_weight: float = DEFAULT_IMAGE_WEIGHT_TRI,
    audio_weight: float = DEFAULT_AUDIO_WEIGHT_TRI,
) -> dict:
    """
    Fuse text, image, and audio emotion scores using weighted average.

    Same logic as fuse_sentiment_trimodal but for emotion labels.

    Args:
        text_scores:  Dict from text emotion model (required)
        image_scores: Dict from BLIP image emotion (optional)
        audio_scores: Dict from audio emotion (optional, should be mapped to text labels)
        text_weight:  Weight for text scores
        image_weight: Weight for image scores
        audio_weight: Weight for audio scores

    Returns:
        A dictionary with fused results.
    """
    # Collect available modalities
    modalities = [("text", text_scores, text_weight)]
    if image_scores is not None:
        modalities.append(("image", image_scores, image_weight))
    if audio_scores is not None:
        modalities.append(("audio", audio_scores, audio_weight))

    # Renormalize weights
    total_weight = sum(w for _, _, w in modalities)
    normalized_weights = [(name, scores, w / total_weight) for name, scores, w in modalities]

    # Get all labels
    all_labels = set()
    for _, scores, _ in normalized_weights:
        all_labels.update(scores.keys())

    # Compute weighted average
    fused_scores = {}
    for label in all_labels:
        fused_scores[label] = sum(
            scores.get(label, 0.0) * weight
            for _, scores, weight in normalized_weights
        )

    # Normalize
    total = sum(fused_scores.values())
    if total > 0:
        fused_scores = {k: round(v / total, 4) for k, v in fused_scores.items()}

    best_label = max(fused_scores, key=fused_scores.get)
    best_score = fused_scores[best_label]

    weight_info = {name: round(w, 3) for name, _, w in normalized_weights}

    return {
        "label": best_label,
        "score": best_score,
        "scores": fused_scores,
        "weights": weight_info,
        "modalities_used": [name for name, _, _ in normalized_weights],
    }


# ---------------------------------------------------------------------------
# Confidence Computation Helpers
# ---------------------------------------------------------------------------
import math


def _compute_confidence_max(scores: dict) -> float:
    """
    Compute confidence as maximum probability.

    Intuition: A model that outputs [0.95, 0.03, 0.02] is more confident
    than one that outputs [0.4, 0.35, 0.25].

    Args:
        scores: Dictionary of label -> probability

    Returns:
        Maximum probability value (between 0 and 1)
    """
    if not scores:
        return 0.0
    return max(scores.values())


def _compute_confidence_entropy(scores: dict) -> float:
    """
    Compute confidence based on entropy (inverse relationship).

    Lower entropy = higher confidence (more peaked distribution).
    Higher entropy = lower confidence (more uniform distribution).

    Formula: confidence = 1 - (H / H_max)
    where H = -sum(p * log(p)) and H_max = log(n_classes)

    Args:
        scores: Dictionary of label -> probability

    Returns:
        Confidence value between 0 (uniform) and 1 (single class)
    """
    if not scores:
        return 0.0

    n_classes = len(scores)
    if n_classes <= 1:
        return 1.0

    # Compute entropy
    entropy = 0.0
    for p in scores.values():
        if p > 0:
            entropy -= p * math.log(p + 1e-10)  # Add small epsilon for stability

    # Maximum entropy for uniform distribution
    max_entropy = math.log(n_classes)

    # Confidence = 1 - normalized entropy
    if max_entropy > 0:
        confidence = 1.0 - (entropy / max_entropy)
    else:
        confidence = 1.0

    return max(0.0, min(1.0, confidence))  # Clamp to [0, 1]


def _compute_confidence(scores: dict, method: str = FUSION_CONFIDENCE) -> float:
    """
    Compute confidence score for a modality's predictions.

    Args:
        scores: Dictionary of label -> probability
        method: Either FUSION_CONFIDENCE (max prob) or FUSION_ENTROPY (inverse entropy)

    Returns:
        Confidence value between 0 and 1
    """
    if method == FUSION_ENTROPY:
        return _compute_confidence_entropy(scores)
    else:
        return _compute_confidence_max(scores)


# ---------------------------------------------------------------------------
# Adaptive Fusion Functions (Research-Grade)
# ---------------------------------------------------------------------------
def fuse_sentiment_adaptive(
    text_scores: dict,
    image_scores: dict = None,
    audio_scores: dict = None,
    base_text_weight: float = DEFAULT_TEXT_WEIGHT_TRI,
    base_image_weight: float = DEFAULT_IMAGE_WEIGHT_TRI,
    base_audio_weight: float = DEFAULT_AUDIO_WEIGHT_TRI,
    confidence_method: str = FUSION_CONFIDENCE,
) -> dict:
    """
    Adaptive fusion with confidence-weighted modality contributions.

    Unlike fixed-weight fusion, this method dynamically adjusts the influence
    of each modality based on its prediction confidence. Modalities that are
    more certain about their predictions receive higher effective weights.

    Mathematical formulation:
        effective_weight_i = base_weight_i × confidence_i
        normalized_weight_i = effective_weight_i / Σ(effective_weight_j)
        fused_score[label] = Σ(normalized_weight_i × score_i[label])

    Args:
        text_scores:  Dict from text sentiment model (required)
        image_scores: Dict from BLIP image sentiment (optional)
        audio_scores: Dict from audio sentiment (optional)
        base_text_weight:  Base weight for text (default 0.5)
        base_image_weight: Base weight for image (default 0.2)
        base_audio_weight: Base weight for audio (default 0.3)
        confidence_method: "confidence" (max prob) or "entropy" (inverse entropy)

    Returns:
        Dictionary with:
          - "label": Predicted sentiment label
          - "score": Confidence of prediction
          - "scores": Dict of fused scores for each label
          - "weights": Dict of final normalized weights per modality
          - "raw_weights": Dict of effective weights before normalization
          - "confidences": Dict of confidence values per modality
          - "modalities_used": List of modalities that contributed
          - "fusion_method": The fusion method used ("adaptive")

    Example:
        >>> # Text is confident (0.9), image is uncertain (0.4)
        >>> text = {"Positive": 0.9, "Neutral": 0.05, "Negative": 0.05}
        >>> image = {"Positive": 0.4, "Neutral": 0.35, "Negative": 0.25}
        >>> result = fuse_sentiment_adaptive(text, image)
        >>> # Text will dominate due to higher confidence
    """
    modalities = []
    confidences = {}
    raw_weights = {}

    # Text modality (always present)
    text_conf = _compute_confidence(text_scores, confidence_method)
    text_effective = base_text_weight * text_conf
    modalities.append(("text", text_scores, text_effective))
    confidences["text"] = round(text_conf, 4)
    raw_weights["text"] = round(text_effective, 4)

    # Image modality (optional)
    if image_scores is not None:
        image_conf = _compute_confidence(image_scores, confidence_method)
        image_effective = base_image_weight * image_conf
        modalities.append(("image", image_scores, image_effective))
        confidences["image"] = round(image_conf, 4)
        raw_weights["image"] = round(image_effective, 4)

    # Audio modality (optional)
    if audio_scores is not None:
        audio_conf = _compute_confidence(audio_scores, confidence_method)
        audio_effective = base_audio_weight * audio_conf
        modalities.append(("audio", audio_scores, audio_effective))
        confidences["audio"] = round(audio_conf, 4)
        raw_weights["audio"] = round(audio_effective, 4)

    # Normalize weights
    total_weight = sum(w for _, _, w in modalities)
    if total_weight == 0:
        # Fallback: equal weights if all confidences are zero
        total_weight = len(modalities)
        normalized_weights = [(name, scores, 1.0 / len(modalities))
                             for name, scores, _ in modalities]
    else:
        normalized_weights = [(name, scores, w / total_weight)
                             for name, scores, w in modalities]

    # Get all labels
    all_labels = set()
    for _, scores, _ in normalized_weights:
        all_labels.update(scores.keys())

    # Compute weighted average
    fused_scores = {}
    for label in all_labels:
        fused_scores[label] = sum(
            scores.get(label, 0.0) * weight
            for _, scores, weight in normalized_weights
        )

    # Normalize to sum to 1
    total = sum(fused_scores.values())
    if total > 0:
        fused_scores = {k: round(v / total, 4) for k, v in fused_scores.items()}

    # Find best label
    best_label = max(fused_scores, key=fused_scores.get)
    best_score = fused_scores[best_label]

    # Build final weight info
    weight_info = {name: round(w, 4) for name, _, w in normalized_weights}

    return {
        "label": best_label,
        "score": best_score,
        "scores": fused_scores,
        "weights": weight_info,
        "raw_weights": raw_weights,
        "confidences": confidences,
        "modalities_used": [name for name, _, _ in normalized_weights],
        "fusion_method": "adaptive",
    }


def fuse_emotions_adaptive(
    text_scores: dict,
    image_scores: dict = None,
    audio_scores: dict = None,
    base_text_weight: float = DEFAULT_TEXT_WEIGHT_TRI,
    base_image_weight: float = DEFAULT_IMAGE_WEIGHT_TRI,
    base_audio_weight: float = DEFAULT_AUDIO_WEIGHT_TRI,
    confidence_method: str = FUSION_CONFIDENCE,
) -> dict:
    """
    Adaptive fusion for emotion scores with confidence weighting.

    Same logic as fuse_sentiment_adaptive but for emotion labels
    (joy, sadness, anger, fear, surprise, disgust, neutral).

    Args:
        text_scores:  Dict from text emotion model (required)
        image_scores: Dict from BLIP image emotion (optional)
        audio_scores: Dict from audio emotion (optional)
        base_text_weight:  Base weight for text
        base_image_weight: Base weight for image
        base_audio_weight: Base weight for audio
        confidence_method: "confidence" or "entropy"

    Returns:
        Same structure as fuse_sentiment_adaptive.
    """
    modalities = []
    confidences = {}
    raw_weights = {}

    # Text modality
    text_conf = _compute_confidence(text_scores, confidence_method)
    text_effective = base_text_weight * text_conf
    modalities.append(("text", text_scores, text_effective))
    confidences["text"] = round(text_conf, 4)
    raw_weights["text"] = round(text_effective, 4)

    # Image modality
    if image_scores is not None:
        image_conf = _compute_confidence(image_scores, confidence_method)
        image_effective = base_image_weight * image_conf
        modalities.append(("image", image_scores, image_effective))
        confidences["image"] = round(image_conf, 4)
        raw_weights["image"] = round(image_effective, 4)

    # Audio modality
    if audio_scores is not None:
        audio_conf = _compute_confidence(audio_scores, confidence_method)
        audio_effective = base_audio_weight * audio_conf
        modalities.append(("audio", audio_scores, audio_effective))
        confidences["audio"] = round(audio_conf, 4)
        raw_weights["audio"] = round(audio_effective, 4)

    # Normalize weights
    total_weight = sum(w for _, _, w in modalities)
    if total_weight == 0:
        total_weight = len(modalities)
        normalized_weights = [(name, scores, 1.0 / len(modalities))
                             for name, scores, _ in modalities]
    else:
        normalized_weights = [(name, scores, w / total_weight)
                             for name, scores, w in modalities]

    # Get all labels
    all_labels = set()
    for _, scores, _ in normalized_weights:
        all_labels.update(scores.keys())

    # Compute weighted average
    fused_scores = {}
    for label in all_labels:
        fused_scores[label] = sum(
            scores.get(label, 0.0) * weight
            for _, scores, weight in normalized_weights
        )

    # Normalize
    total = sum(fused_scores.values())
    if total > 0:
        fused_scores = {k: round(v / total, 4) for k, v in fused_scores.items()}

    best_label = max(fused_scores, key=fused_scores.get)
    best_score = fused_scores[best_label]

    weight_info = {name: round(w, 4) for name, _, w in normalized_weights}

    return {
        "label": best_label,
        "score": best_score,
        "scores": fused_scores,
        "weights": weight_info,
        "raw_weights": raw_weights,
        "confidences": confidences,
        "modalities_used": [name for name, _, _ in normalized_weights],
        "fusion_method": "adaptive",
    }


# ---------------------------------------------------------------------------
# Unified Fusion Interface (Supports Both Fixed and Adaptive)
# ---------------------------------------------------------------------------
def fuse_multimodal(
    text_scores: dict,
    image_scores: dict = None,
    audio_scores: dict = None,
    fusion_strategy: str = FUSION_CONFIDENCE,
    base_text_weight: float = DEFAULT_TEXT_WEIGHT_TRI,
    base_image_weight: float = DEFAULT_IMAGE_WEIGHT_TRI,
    base_audio_weight: float = DEFAULT_AUDIO_WEIGHT_TRI,
    score_type: str = "sentiment",
    image_confidence: float = None,
    audio_confidence: float = None,
    min_modality_confidence: float = 0.0,
) -> dict:
    """
    Unified multimodal fusion interface supporting multiple strategies.

    This is the recommended entry point for fusion operations, as it provides
    a consistent interface regardless of the fusion strategy used.

    Args:
        text_scores:  Dict from text model (required)
        image_scores: Dict from image model (optional)
        audio_scores: Dict from audio model (optional)
        fusion_strategy: One of:
            - "fixed": Original fixed-weight fusion
            - "confidence": Confidence-weighted adaptive (max prob)
            - "entropy": Entropy-based adaptive fusion
        base_text_weight:  Base/fixed weight for text
        base_image_weight: Base/fixed weight for image
        base_audio_weight: Base/fixed weight for audio
        score_type: "sentiment" or "emotion"
        image_confidence: External confidence for image (e.g., caption_confidence)
        audio_confidence: External confidence for audio (e.g., reliability_score)
        min_modality_confidence: Minimum confidence to include a modality (0.0-1.0)
            Set to 0.4 to skip unreliable modalities

    Returns:
        Fusion result dictionary (structure varies by strategy)
    """
    # Apply confidence thresholding
    effective_image_scores = image_scores
    effective_audio_scores = audio_scores
    skipped_modalities = []

    if min_modality_confidence > 0:
        # Check image confidence
        if image_scores and image_confidence is not None:
            if image_confidence < min_modality_confidence:
                effective_image_scores = None
                skipped_modalities.append(f"image (conf={image_confidence:.2f})")

        # Check audio confidence
        if audio_scores and audio_confidence is not None:
            if audio_confidence < min_modality_confidence:
                effective_audio_scores = None
                skipped_modalities.append(f"audio (conf={audio_confidence:.2f})")

    if fusion_strategy == FUSION_FIXED:
        # Use original fixed-weight fusion
        if score_type == "sentiment":
            result = fuse_sentiment_trimodal(
                text_scores, effective_image_scores, effective_audio_scores,
                base_text_weight, base_image_weight, base_audio_weight
            )
        else:
            result = fuse_emotions_trimodal(
                text_scores, effective_image_scores, effective_audio_scores,
                base_text_weight, base_image_weight, base_audio_weight
            )
    else:
        # Use adaptive fusion
        if score_type == "sentiment":
            result = fuse_sentiment_adaptive(
                text_scores, effective_image_scores, effective_audio_scores,
                base_text_weight, base_image_weight, base_audio_weight,
                confidence_method=fusion_strategy
            )
        else:
            result = fuse_emotions_adaptive(
                text_scores, effective_image_scores, effective_audio_scores,
                base_text_weight, base_image_weight, base_audio_weight,
                confidence_method=fusion_strategy
            )

    # Add info about skipped modalities
    if skipped_modalities:
        result["skipped_modalities"] = skipped_modalities

    return result


# ---------------------------------------------------------------------------
# Quick test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("FUSION MODULE TEST")
    print("=" * 70)

    # Example: simulate text and image outputs
    text_sent = {"Positive": 0.80, "Neutral": 0.10, "Negative": 0.10}
    img_sent = {"Positive": 0.60, "Neutral": 0.25, "Negative": 0.15}

    print("\n--- BIMODAL SENTIMENT FUSION (Text + Image) ---")
    print(f"Text scores:  {text_sent}")
    print(f"Image scores: {img_sent}")

    # Fixed fusion
    result = fuse_sentiment(text_sent, img_sent)
    print(f"\n[Fixed Fusion] Label: {result['label']} ({result['score']:.2%})")
    print(f"  Weights: text={result['text_weight']}, image={result['image_weight']}")

    # Adaptive fusion
    result_adaptive = fuse_sentiment_adaptive(text_sent, img_sent)
    print(f"\n[Adaptive Fusion] Label: {result_adaptive['label']} ({result_adaptive['score']:.2%})")
    print(f"  Confidences: {result_adaptive['confidences']}")
    print(f"  Final weights: {result_adaptive['weights']}")

    print("\n" + "-" * 70)
    print("--- SCENARIO: Uncertain Image vs Confident Text ---")
    text_confident = {"Positive": 0.95, "Neutral": 0.03, "Negative": 0.02}
    img_uncertain = {"Positive": 0.40, "Neutral": 0.35, "Negative": 0.25}
    print(f"Text (confident): {text_confident}")
    print(f"Image (uncertain): {img_uncertain}")

    fixed_result = fuse_sentiment(text_confident, img_uncertain)
    print(f"\n[Fixed] Final positive score: {fixed_result['scores']['Positive']:.4f}")

    adaptive_result = fuse_sentiment_adaptive(text_confident, img_uncertain)
    print(f"[Adaptive] Final positive score: {adaptive_result['scores']['Positive']:.4f}")
    print(f"  Text confidence: {adaptive_result['confidences']['text']:.2%}")
    print(f"  Image confidence: {adaptive_result['confidences']['image']:.2%}")
    print(f"  => Text gets {adaptive_result['weights']['text']:.1%} weight (vs fixed 70%)")

    print("\n" + "-" * 70)
    print("--- TRIMODAL FUSION (Text + Image + Audio) ---")
    audio_sent = {"Positive": 0.70, "Neutral": 0.20, "Negative": 0.10}
    print(f"Text scores:  {text_sent}")
    print(f"Image scores: {img_sent}")
    print(f"Audio scores: {audio_sent}")

    tri_fixed = fuse_sentiment_trimodal(text_sent, img_sent, audio_sent)
    print(f"\n[Fixed Trimodal] Label: {tri_fixed['label']} ({tri_fixed['score']:.2%})")
    print(f"  Weights: {tri_fixed['weights']}")

    tri_adaptive = fuse_sentiment_adaptive(text_sent, img_sent, audio_sent)
    print(f"\n[Adaptive Trimodal] Label: {tri_adaptive['label']} ({tri_adaptive['score']:.2%})")
    print(f"  Confidences: {tri_adaptive['confidences']}")
    print(f"  Final weights: {tri_adaptive['weights']}")

    print("\n" + "-" * 70)
    print("--- ENTROPY-BASED ADAPTIVE FUSION ---")
    entropy_result = fuse_sentiment_adaptive(
        text_confident, img_uncertain,
        confidence_method=FUSION_ENTROPY
    )
    print(f"[Entropy-based] Confidences: {entropy_result['confidences']}")
    print(f"  Final weights: {entropy_result['weights']}")

    print("\n" + "-" * 70)
    print("--- UNIFIED INTERFACE TEST ---")
    unified_fixed = fuse_multimodal(text_sent, img_sent, fusion_strategy=FUSION_FIXED)
    unified_adaptive = fuse_multimodal(text_sent, img_sent, fusion_strategy=FUSION_CONFIDENCE)
    print(f"[Unified Fixed]    Label: {unified_fixed['label']}")
    print(f"[Unified Adaptive] Label: {unified_adaptive['label']}")

    print("\n" + "=" * 70)
    print("All fusion tests completed successfully!")
    print("=" * 70)
