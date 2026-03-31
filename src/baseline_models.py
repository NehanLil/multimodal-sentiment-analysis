"""
Baseline Sentiment Models
=========================
Provides VADER and TextBlob sentiment analysis for comparison with the
main transformer-based model.

These serve as baselines to demonstrate the improvement from using
modern transformer models over traditional lexicon-based approaches.
"""

from typing import Dict, Any


# ---------------------------------------------------------------------------
# VADER Sentiment Analyzer (Rule-based, lexicon approach)
# ---------------------------------------------------------------------------
def get_vader_analyzer():
    """Lazy-load VADER to avoid import overhead."""
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    # Ensure vader_lexicon is downloaded
    try:
        nltk.data.find('sentiment/vader_lexicon.zip')
    except LookupError:
        nltk.download('vader_lexicon', quiet=True)

    return SentimentIntensityAnalyzer()


def predict_sentiment_vader(text: str) -> Dict[str, Any]:
    """
    Analyze sentiment using VADER (Valence Aware Dictionary and sEntiment Reasoner).

    VADER is specifically tuned for social media text and handles:
    - Emoticons and emojis
    - Slang and abbreviations
    - Punctuation emphasis (e.g., "great!!!")
    - Capitalization for emphasis

    Args:
        text: Input text to analyze

    Returns:
        Dict with label, score, and detailed scores
    """
    analyzer = get_vader_analyzer()
    scores = analyzer.polarity_scores(text)

    # VADER returns: neg, neu, pos, compound
    # compound is the overall score from -1 to 1
    compound = scores['compound']

    # Convert to label based on compound score thresholds
    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    # Normalize scores to probabilities (they already sum close to 1)
    total = scores['neg'] + scores['neu'] + scores['pos']
    if total > 0:
        normalized_scores = {
            "Negative": scores['neg'] / total,
            "Neutral": scores['neu'] / total,
            "Positive": scores['pos'] / total,
        }
    else:
        normalized_scores = {"Negative": 0.33, "Neutral": 0.34, "Positive": 0.33}

    # Get confidence as the score of the predicted label
    confidence = normalized_scores[label]

    return {
        "label": label,
        "score": confidence,
        "scores": normalized_scores,
        "compound": compound,  # Include raw compound for reference
        "model": "VADER",
        "type": "Lexicon-based"
    }


# ---------------------------------------------------------------------------
# TextBlob Sentiment Analyzer (Pattern-based)
# ---------------------------------------------------------------------------
def predict_sentiment_textblob(text: str) -> Dict[str, Any]:
    """
    Analyze sentiment using TextBlob.

    TextBlob uses a pattern-based approach trained on movie reviews.
    It returns polarity (-1 to 1) and subjectivity (0 to 1).

    Args:
        text: Input text to analyze

    Returns:
        Dict with label, score, and detailed scores
    """
    from textblob import TextBlob

    blob = TextBlob(text)
    polarity = blob.sentiment.polarity  # -1 to 1
    subjectivity = blob.sentiment.subjectivity  # 0 to 1

    # Convert polarity to label
    if polarity > 0.1:
        label = "Positive"
    elif polarity < -0.1:
        label = "Negative"
    else:
        label = "Neutral"

    # Convert polarity to pseudo-probabilities
    # Map [-1, 1] to probability distribution
    if polarity >= 0:
        pos_score = 0.33 + (polarity * 0.67)  # 0.33 to 1.0
        neg_score = 0.33 * (1 - polarity)      # 0.33 to 0
        neu_score = 1 - pos_score - neg_score
    else:
        neg_score = 0.33 + (abs(polarity) * 0.67)  # 0.33 to 1.0
        pos_score = 0.33 * (1 - abs(polarity))      # 0.33 to 0
        neu_score = 1 - pos_score - neg_score

    # Ensure non-negative and normalize
    scores = {
        "Positive": max(0, pos_score),
        "Neutral": max(0, neu_score),
        "Negative": max(0, neg_score),
    }
    total = sum(scores.values())
    scores = {k: v / total for k, v in scores.items()}

    confidence = scores[label]

    return {
        "label": label,
        "score": confidence,
        "scores": scores,
        "polarity": polarity,
        "subjectivity": subjectivity,
        "model": "TextBlob",
        "type": "Pattern-based"
    }


# ---------------------------------------------------------------------------
# Convenience function to get all baseline predictions
# ---------------------------------------------------------------------------
def predict_all_baselines(text: str) -> Dict[str, Dict[str, Any]]:
    """
    Run all baseline models on the input text.

    Args:
        text: Input text to analyze

    Returns:
        Dict mapping model name to its prediction
    """
    return {
        "VADER": predict_sentiment_vader(text),
        "TextBlob": predict_sentiment_textblob(text),
    }
