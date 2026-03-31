"""
Text Sentiment Analysis Module
===============================
Uses the pretrained cardiffnlp/twitter-roberta-base-sentiment-latest model
to classify social media text into:  Negative / Neutral / Positive

This model was trained on ~124M tweets (2018-2021) and fine-tuned on the
TweetEval sentiment benchmark, making it ideal for social media text.

Reference: https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest
"""

from transformers import AutoModelForSequenceClassification, AutoTokenizer, AutoConfig
import numpy as np
from scipy.special import softmax


# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"

# Cache for lazy loading
_tokenizer = None
_config = None
_model = None


def _load_model():
    """Lazy load the sentiment model, tokenizer, and config."""
    global _tokenizer, _config, _model

    if _model is None:
        print(f"[TextSentiment] Loading model: {MODEL_NAME} ...")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _config = AutoConfig.from_pretrained(MODEL_NAME)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        print("[TextSentiment] Model loaded successfully.")

    return _tokenizer, _config, _model


# ---------------------------------------------------------------------------
# Preprocessing (recommended by the model authors)
# ---------------------------------------------------------------------------
def _preprocess_for_roberta(text: str) -> str:
    """
    Apply the preprocessing recommended by cardiffnlp:
    - Replace @mentions with '@user'
    - Replace URLs with 'http'

    This matches what the model saw during training.
    """
    tokens = []
    for token in text.split(" "):
        if token.startswith("@") and len(token) > 1:
            token = "@user"
        elif token.startswith("http"):
            token = "http"
        tokens.append(token)
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# Main Sentiment Prediction Function
# ---------------------------------------------------------------------------
def predict_sentiment(text: str) -> dict:
    """
    Predict the sentiment of the input text.

    Args:
        text: The input text string (already normalized or raw).

    Returns:
        A dictionary with:
          - "label": The predicted sentiment label (Negative/Neutral/Positive)
          - "score": Confidence score for the predicted label (0 to 1)
          - "scores": Dict of all label → score mappings
                      e.g. {"Negative": 0.72, "Neutral": 0.23, "Positive": 0.05}

    Example:
        >>> result = predict_sentiment("I love this movie!")
        >>> print(result["label"])  # "Positive"
        >>> print(result["score"])  # 0.95
    """
    tokenizer, config, model = _load_model()

    # Step 1: Preprocess text for the RoBERTa model
    processed = _preprocess_for_roberta(text)

    # Step 2: Tokenize
    encoded = tokenizer(processed, return_tensors="pt", truncation=True, max_length=512)

    # Step 3: Get model output (logits)
    output = model(**encoded)
    logits = output.logits[0].detach().numpy()

    # Step 4: Convert logits to probabilities using softmax
    probs = softmax(logits)

    # Step 5: Build the result dictionary
    scores_dict = {}
    for i, prob in enumerate(probs):
        label = config.id2label[i].capitalize()  # Normalize: negative→Negative, etc.
        scores_dict[label] = round(float(prob), 4)

    # Find the label with the highest probability
    best_idx = int(np.argmax(probs))
    best_label = config.id2label[best_idx].capitalize()
    best_score = round(float(probs[best_idx]), 4)

    return {
        "label": best_label,
        "score": best_score,
        "scores": scores_dict,
    }


# ---------------------------------------------------------------------------
# Quick test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    test_texts = [
        "I love this weather! So beautiful today ☀️",
        "This is the worst day of my life...",
        "Just had lunch. It was okay.",
        "OMG this concert was absolutely AMAZING 🔥🔥🔥",
    ]
    for text in test_texts:
        result = predict_sentiment(text)
        print(f"Text: {text}")
        print(f"  Sentiment: {result['label']} ({result['score']:.2%})")
        print(f"  All scores: {result['scores']}")
        print()
