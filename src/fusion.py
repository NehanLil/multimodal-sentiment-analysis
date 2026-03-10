"""
Multimodal Fusion Module
=========================
Combines text-based and image-based predictions using a weighted average
(Late Fusion strategy).

How Late Fusion Works:
  ┌──────────────┐     ┌──────────────┐
  │  Text Model  │     │  Image Model │
  │  (RoBERTa)   │     │    (CLIP)    │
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
  - CLIP was not specifically trained for sentiment analysis

The weights are configurable so users can experiment with different balances.
"""


# ---------------------------------------------------------------------------
# Default Weights
# ---------------------------------------------------------------------------
DEFAULT_TEXT_WEIGHT = 0.7
DEFAULT_IMAGE_WEIGHT = 0.3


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
        image_scores: Dict from CLIP image sentiment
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
        image_scores: Dict from CLIP image emotion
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
