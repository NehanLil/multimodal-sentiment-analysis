"""
Unit Tests for Baseline Sentiment Models
=========================================
Tests VADER and TextBlob sentiment analysis functions.
Run with:  python -m pytest tests/test_baseline_models.py -v
"""

import sys
import os
import pytest

# Add project root to path so we can import src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.baseline_models import (
    predict_sentiment_vader,
    predict_sentiment_textblob,
    predict_all_baselines,
)


# -----------------------------------------------------------------------
# Test: VADER Sentiment Analyzer
# -----------------------------------------------------------------------
class TestVaderSentiment:
    def test_positive_text(self):
        """VADER should detect positive sentiment."""
        result = predict_sentiment_vader("I love this! It's amazing and wonderful!")
        assert result["label"] == "Positive"
        assert result["score"] > 0.3
        assert result["compound"] > 0

    def test_negative_text(self):
        """VADER should detect negative sentiment."""
        result = predict_sentiment_vader("This is terrible. I hate it so much.")
        assert result["label"] == "Negative"
        assert result["compound"] < 0

    def test_neutral_text(self):
        """VADER should detect neutral sentiment."""
        result = predict_sentiment_vader("The meeting is scheduled for tomorrow.")
        assert result["label"] == "Neutral"
        assert abs(result["compound"]) < 0.3

    def test_result_structure(self):
        """VADER result should have expected structure."""
        result = predict_sentiment_vader("Test text")
        assert "label" in result
        assert "score" in result
        assert "scores" in result
        assert "compound" in result
        assert "model" in result
        assert "type" in result
        assert result["model"] == "VADER"
        assert result["type"] == "Lexicon-based"

    def test_scores_sum_to_one(self):
        """VADER scores should sum to approximately 1."""
        result = predict_sentiment_vader("Some random text here")
        total = sum(result["scores"].values())
        assert abs(total - 1.0) < 0.01

    def test_emoji_handling(self):
        """VADER should handle emojis (social media feature)."""
        result = predict_sentiment_vader("Great job! 😊👍")
        assert result["label"] == "Positive"

    def test_punctuation_emphasis(self):
        """VADER should recognize emphasis from punctuation."""
        low_emphasis = predict_sentiment_vader("Good job")
        high_emphasis = predict_sentiment_vader("Good job!!!")
        # More exclamation marks should increase positive score
        assert high_emphasis["compound"] >= low_emphasis["compound"]

    def test_capitalization_emphasis(self):
        """VADER should recognize emphasis from capitalization."""
        normal = predict_sentiment_vader("I love it")
        emphasized = predict_sentiment_vader("I LOVE it")
        assert emphasized["compound"] >= normal["compound"]

    def test_empty_string(self):
        """VADER should handle empty string gracefully."""
        result = predict_sentiment_vader("")
        assert result["label"] == "Neutral"


# -----------------------------------------------------------------------
# Test: TextBlob Sentiment Analyzer
# -----------------------------------------------------------------------
class TestTextBlobSentiment:
    def test_positive_text(self):
        """TextBlob should detect positive sentiment."""
        result = predict_sentiment_textblob("I love this wonderful product!")
        assert result["label"] == "Positive"
        assert result["polarity"] > 0

    def test_negative_text(self):
        """TextBlob should detect negative sentiment."""
        result = predict_sentiment_textblob("This is horrible and disappointing.")
        assert result["label"] == "Negative"
        assert result["polarity"] < 0

    def test_neutral_text(self):
        """TextBlob should detect neutral sentiment."""
        result = predict_sentiment_textblob("The box is on the table.")
        assert result["label"] == "Neutral"
        assert abs(result["polarity"]) < 0.2

    def test_result_structure(self):
        """TextBlob result should have expected structure."""
        result = predict_sentiment_textblob("Test text")
        assert "label" in result
        assert "score" in result
        assert "scores" in result
        assert "polarity" in result
        assert "subjectivity" in result
        assert "model" in result
        assert "type" in result
        assert result["model"] == "TextBlob"
        assert result["type"] == "Pattern-based"

    def test_scores_sum_to_one(self):
        """TextBlob scores should sum to approximately 1."""
        result = predict_sentiment_textblob("Some random text here")
        total = sum(result["scores"].values())
        assert abs(total - 1.0) < 0.01

    def test_polarity_range(self):
        """Polarity should be between -1 and 1."""
        texts = [
            "I absolutely love this!",
            "This is neutral.",
            "I hate everything about this.",
        ]
        for text in texts:
            result = predict_sentiment_textblob(text)
            assert -1 <= result["polarity"] <= 1

    def test_subjectivity_range(self):
        """Subjectivity should be between 0 and 1."""
        texts = [
            "I think this is great!",  # Subjective
            "The Earth orbits the Sun.",  # Objective
        ]
        for text in texts:
            result = predict_sentiment_textblob(text)
            assert 0 <= result["subjectivity"] <= 1

    def test_empty_string(self):
        """TextBlob should handle empty string gracefully."""
        result = predict_sentiment_textblob("")
        assert result["label"] == "Neutral"


# -----------------------------------------------------------------------
# Test: All Baselines Combined
# -----------------------------------------------------------------------
class TestAllBaselines:
    def test_predict_all_returns_both_models(self):
        """predict_all_baselines should return both VADER and TextBlob."""
        result = predict_all_baselines("Test text")
        assert "VADER" in result
        assert "TextBlob" in result

    def test_both_models_agree_on_clear_sentiment(self):
        """Both models should agree on clearly positive/negative text."""
        positive_result = predict_all_baselines("I absolutely love this! Best ever!")
        assert positive_result["VADER"]["label"] == "Positive"
        assert positive_result["TextBlob"]["label"] == "Positive"

        negative_result = predict_all_baselines("This is terrible! Worst experience!")
        assert negative_result["VADER"]["label"] == "Negative"
        assert negative_result["TextBlob"]["label"] == "Negative"

    def test_both_results_complete(self):
        """Both model results should have complete structure."""
        result = predict_all_baselines("Some text here")

        # VADER specific
        assert "compound" in result["VADER"]
        assert "type" in result["VADER"]

        # TextBlob specific
        assert "polarity" in result["TextBlob"]
        assert "subjectivity" in result["TextBlob"]


# -----------------------------------------------------------------------
# Test: Edge Cases
# -----------------------------------------------------------------------
class TestEdgeCases:
    def test_very_long_text(self):
        """Models should handle long text."""
        long_text = "I love this! " * 100
        vader_result = predict_sentiment_vader(long_text)
        textblob_result = predict_sentiment_textblob(long_text)
        assert vader_result["label"] == "Positive"
        assert textblob_result["label"] == "Positive"

    def test_special_characters(self):
        """Models should handle special characters."""
        text = "Hello! @user #hashtag https://url.com 😊"
        vader_result = predict_sentiment_vader(text)
        textblob_result = predict_sentiment_textblob(text)
        # Should not crash
        assert "label" in vader_result
        assert "label" in textblob_result

    def test_unicode_text(self):
        """Models should handle unicode."""
        text = "J'aime ça! C'est magnifique! 日本語"
        vader_result = predict_sentiment_vader(text)
        textblob_result = predict_sentiment_textblob(text)
        # Should not crash
        assert "label" in vader_result
        assert "label" in textblob_result

    def test_sarcasm_limitation(self):
        """Document known limitation: sarcasm detection is poor."""
        # This tests that we're aware of the limitation
        # Sarcastic text is often misclassified by lexicon-based methods
        sarcastic = "Oh great, another meeting. Just what I needed."
        # Both models may struggle with sarcasm - this is expected
        vader_result = predict_sentiment_vader(sarcastic)
        # We're not asserting correctness, just that it doesn't crash
        assert "label" in vader_result


# -----------------------------------------------------------------------
# Run tests directly
# -----------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
