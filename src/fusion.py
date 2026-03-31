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
"""


# ---------------------------------------------------------------------------
# Default Weights (Bimodal: Text + Image)
# ---------------------------------------------------------------------------
DEFAULT_TEXT_WEIGHT = 0.7
DEFAULT_IMAGE_WEIGHT = 0.3

# ---------------------------------------------------------------------------
# Default Weights (Trimodal: Text + Image + Audio)
# ---------------------------------------------------------------------------
DEFAULT_TEXT_WEIGHT_TRI = 0.5
DEFAULT_IMAGE_WEIGHT_TRI = 0.2
DEFAULT_AUDIO_WEIGHT_TRI = 0.3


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
# Quick test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Example: simulate text and image outputs
    text_sent = {"Positive": 0.80, "Neutral": 0.10, "Negative": 0.10}
    img_sent = {"Positive": 0.60, "Neutral": 0.25, "Negative": 0.15}

    result = fuse_sentiment(text_sent, img_sent)
    print("Sentiment Fusion:")
    print(f"  Label: {result['label']} ({result['score']:.2%})")
    print(f"  Scores: {result['scores']}")
    print()

    text_emo = {"joy": 0.70, "surprise": 0.10, "anger": 0.05,
                "sadness": 0.05, "fear": 0.03, "disgust": 0.02, "neutral": 0.05}
    img_emo = {"joy": 0.50, "surprise": 0.15, "anger": 0.05,
               "sadness": 0.10, "fear": 0.05, "disgust": 0.05, "neutral": 0.10}

    result = fuse_emotions(text_emo, img_emo)
    print("Emotion Fusion:")
    print(f"  Label: {result['label']} ({result['score']:.2%})")
    print(f"  Scores: {result['scores']}")
