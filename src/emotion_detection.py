"""
Emotion Detection Module
=========================
Uses the pretrained j-hartmann/emotion-english-distilroberta-base model
to classify text into 7 Ekman emotion categories:

  anger, disgust, fear, joy, neutral, sadness, surprise

This model is a fine-tuned DistilRoBERTa trained on 6 diverse datasets
covering Twitter, Reddit, student self-reports, and TV dialogue.

Reference: https://huggingface.co/j-hartmann/emotion-english-distilroberta-base
"""

from transformers import pipeline


# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

# Cache for lazy loading
_classifier = None


def _load_classifier():
    """Lazy load the emotion classification pipeline."""
    global _classifier

    if _classifier is None:
        print(f"[Emotion] Loading model: {MODEL_NAME} ...")
        _classifier = pipeline(
            "text-classification",
            model=MODEL_NAME,
            top_k=None,  # Return all labels with their scores
            truncation=True,
            max_length=512,
        )
        print("[Emotion] Model loaded successfully.")

    return _classifier


# Mapping of emotions to user-friendly emoji (for display purposes)
EMOTION_EMOJI = {
    "anger": "🤬",
    "disgust": "🤢",
    "fear": "😨",
    "joy": "😀",
    "neutral": "😐",
    "sadness": "😭",
    "surprise": "😲",
}


# ---------------------------------------------------------------------------
# Main Emotion Prediction Function
# ---------------------------------------------------------------------------
def predict_emotions(text: str) -> dict:
    """
    Predict the emotions expressed in the input text.

    Args:
        text: The input text string.

    Returns:
        A dictionary with:
          - "label": The dominant emotion (e.g., "joy")
          - "score": Confidence of the dominant emotion (0 to 1)
          - "scores": Dict of all emotion → score mappings
                      e.g. {"joy": 0.85, "surprise": 0.05, ...}
          - "emoji": Emoji for the dominant emotion

    Example:
        >>> result = predict_emotions("I'm so happy today!")
        >>> print(result["label"])  # "joy"
        >>> print(result["emoji"])  # "😀"
    """
    classifier = _load_classifier()

    # The pipeline returns a list of dicts: [{"label": "joy", "score": 0.95}, ...]
    raw_results = classifier(text)[0]

    # Build scores dictionary
    scores_dict = {}
    for item in raw_results:
        scores_dict[item["label"]] = round(float(item["score"]), 4)

    # Find the dominant emotion
    best = max(raw_results, key=lambda x: x["score"])
    best_label = best["label"]
    best_score = round(float(best["score"]), 4)

    return {
        "label": best_label,
        "score": best_score,
        "scores": scores_dict,
        "emoji": EMOTION_EMOJI.get(best_label, "❓"),
    }


# ---------------------------------------------------------------------------
# Quick test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_texts = [
        "I love this! It's the best thing ever!",
        "I can't believe they did that to me...",
        "What?! That's incredible, I didn't expect that!",
        "I'm so scared of what might happen next.",
        "This food is absolutely disgusting.",
        "Everything is fine, just a normal day.",
    ]
    for text in test_texts:
        result = predict_emotions(text)
        print(f"Text: {text}")
        print(f"  Emotion: {result['emoji']} {result['label']} ({result['score']:.2%})")
        print(f"  All: {result['scores']}")
        print()
