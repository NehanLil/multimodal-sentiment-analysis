"""
Unit Tests for Multimodal Fusion Module
=======================================
Tests both fixed-weight and adaptive confidence-weighted fusion strategies.
Run with:  python -m pytest tests/test_fusion.py -v
"""

import sys
import os
import math
import pytest

# Add project root to path so we can import src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.fusion import (
    # Constants
    DEFAULT_TEXT_WEIGHT,
    DEFAULT_IMAGE_WEIGHT,
    DEFAULT_TEXT_WEIGHT_TRI,
    DEFAULT_IMAGE_WEIGHT_TRI,
    DEFAULT_AUDIO_WEIGHT_TRI,
    FUSION_FIXED,
    FUSION_CONFIDENCE,
    FUSION_ENTROPY,
    # Fixed fusion functions
    fuse_sentiment,
    fuse_emotions,
    fuse_sentiment_trimodal,
    fuse_emotions_trimodal,
    # Adaptive fusion functions
    fuse_sentiment_adaptive,
    fuse_emotions_adaptive,
    # Helper functions
    _compute_confidence_max,
    _compute_confidence_entropy,
    _compute_confidence,
    # Unified interface
    fuse_multimodal,
)


# -----------------------------------------------------------------------
# Sample Data Fixtures
# -----------------------------------------------------------------------
@pytest.fixture
def text_scores_positive():
    return {"Positive": 0.80, "Neutral": 0.10, "Negative": 0.10}


@pytest.fixture
def text_scores_confident():
    return {"Positive": 0.95, "Neutral": 0.03, "Negative": 0.02}


@pytest.fixture
def image_scores_positive():
    return {"Positive": 0.60, "Neutral": 0.25, "Negative": 0.15}


@pytest.fixture
def image_scores_uncertain():
    return {"Positive": 0.40, "Neutral": 0.35, "Negative": 0.25}


@pytest.fixture
def audio_scores_positive():
    return {"Positive": 0.70, "Neutral": 0.20, "Negative": 0.10}


@pytest.fixture
def emotion_scores_text():
    return {
        "joy": 0.70, "surprise": 0.10, "anger": 0.05,
        "sadness": 0.05, "fear": 0.03, "disgust": 0.02, "neutral": 0.05
    }


@pytest.fixture
def emotion_scores_image():
    return {
        "joy": 0.50, "surprise": 0.15, "anger": 0.05,
        "sadness": 0.10, "fear": 0.05, "disgust": 0.05, "neutral": 0.10
    }


# -----------------------------------------------------------------------
# Test: Confidence Computation Helpers
# -----------------------------------------------------------------------
class TestConfidenceHelpers:
    def test_confidence_max_basic(self):
        """Max confidence should return the highest probability."""
        scores = {"Positive": 0.8, "Neutral": 0.1, "Negative": 0.1}
        assert _compute_confidence_max(scores) == 0.8

    def test_confidence_max_uniform(self):
        """Uniform distribution should return low confidence."""
        scores = {"Positive": 0.33, "Neutral": 0.34, "Negative": 0.33}
        conf = _compute_confidence_max(scores)
        assert conf == 0.34

    def test_confidence_max_perfect(self):
        """Perfect certainty should return 1.0."""
        scores = {"Positive": 1.0, "Neutral": 0.0, "Negative": 0.0}
        assert _compute_confidence_max(scores) == 1.0

    def test_confidence_max_empty(self):
        """Empty dict should return 0."""
        assert _compute_confidence_max({}) == 0.0

    def test_confidence_entropy_uniform(self):
        """Uniform distribution should have low confidence (high entropy)."""
        scores = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
        conf = _compute_confidence_entropy(scores)
        # Uniform = max entropy = 0 confidence
        assert conf < 0.1

    def test_confidence_entropy_peaked(self):
        """Peaked distribution should have high confidence (low entropy)."""
        scores = {"A": 0.95, "B": 0.02, "C": 0.02, "D": 0.01}
        conf = _compute_confidence_entropy(scores)
        assert conf > 0.7

    def test_confidence_entropy_perfect(self):
        """Perfect certainty should return ~1.0."""
        scores = {"Positive": 1.0, "Neutral": 0.0, "Negative": 0.0}
        conf = _compute_confidence_entropy(scores)
        assert conf > 0.99

    def test_confidence_entropy_empty(self):
        """Empty dict should return 0."""
        assert _compute_confidence_entropy({}) == 0.0

    def test_compute_confidence_method_selection(self):
        """_compute_confidence should use correct method based on parameter."""
        scores = {"Positive": 0.8, "Neutral": 0.1, "Negative": 0.1}
        max_conf = _compute_confidence(scores, FUSION_CONFIDENCE)
        entropy_conf = _compute_confidence(scores, FUSION_ENTROPY)
        # Max confidence should be exactly 0.8
        assert max_conf == 0.8
        # Entropy confidence for [0.8, 0.1, 0.1] is ~0.42 (calculated correctly)
        # The distribution is moderately peaked, not highly confident
        assert 0.3 < entropy_conf < 0.6


# -----------------------------------------------------------------------
# Test: Fixed Bimodal Fusion
# -----------------------------------------------------------------------
class TestFixedBimodalFusion:
    def test_basic_fusion(self, text_scores_positive, image_scores_positive):
        """Basic fusion should combine scores with default weights."""
        result = fuse_sentiment(text_scores_positive, image_scores_positive)
        assert result["label"] == "Positive"
        assert 0.7 <= result["score"] <= 0.8

    def test_result_structure(self, text_scores_positive, image_scores_positive):
        """Result should have expected structure."""
        result = fuse_sentiment(text_scores_positive, image_scores_positive)
        assert "label" in result
        assert "score" in result
        assert "scores" in result
        assert "text_weight" in result
        assert "image_weight" in result

    def test_scores_sum_to_one(self, text_scores_positive, image_scores_positive):
        """Fused scores should sum to approximately 1."""
        result = fuse_sentiment(text_scores_positive, image_scores_positive)
        total = sum(result["scores"].values())
        assert abs(total - 1.0) < 0.01

    def test_custom_weights(self, text_scores_positive, image_scores_positive):
        """Custom weights should be respected."""
        result = fuse_sentiment(
            text_scores_positive, image_scores_positive,
            text_weight=0.5, image_weight=0.5
        )
        assert result["text_weight"] == 0.5
        assert result["image_weight"] == 0.5

    def test_text_dominant_weight(self, text_scores_positive, image_scores_uncertain):
        """Text should dominate when weighted higher."""
        # Image has Positive: 0.4, text has Positive: 0.8
        result = fuse_sentiment(
            text_scores_positive, image_scores_uncertain,
            text_weight=0.9, image_weight=0.1
        )
        # Fused positive should be close to text's positive
        assert result["scores"]["Positive"] > 0.7

    def test_emotion_fusion(self, emotion_scores_text, emotion_scores_image):
        """Emotion fusion should work correctly."""
        result = fuse_emotions(emotion_scores_text, emotion_scores_image)
        assert result["label"] == "joy"
        assert result["score"] > 0.5


# -----------------------------------------------------------------------
# Test: Fixed Trimodal Fusion
# -----------------------------------------------------------------------
class TestFixedTrimodalFusion:
    def test_all_three_modalities(
        self, text_scores_positive, image_scores_positive, audio_scores_positive
    ):
        """Trimodal fusion should use all three modalities."""
        result = fuse_sentiment_trimodal(
            text_scores_positive, image_scores_positive, audio_scores_positive
        )
        assert result["label"] == "Positive"
        assert len(result["modalities_used"]) == 3

    def test_weight_renormalization_two_modalities(
        self, text_scores_positive, image_scores_positive
    ):
        """Weights should renormalize when audio is missing."""
        result = fuse_sentiment_trimodal(
            text_scores_positive, image_scores_positive, audio_scores=None
        )
        assert len(result["modalities_used"]) == 2
        # Weights should sum to 1
        total_weight = sum(result["weights"].values())
        assert abs(total_weight - 1.0) < 0.01

    def test_text_only(self, text_scores_positive):
        """Should work with text only."""
        result = fuse_sentiment_trimodal(
            text_scores_positive, image_scores=None, audio_scores=None
        )
        assert len(result["modalities_used"]) == 1
        assert result["weights"]["text"] == 1.0

    def test_emotion_trimodal(
        self, emotion_scores_text, emotion_scores_image
    ):
        """Emotion trimodal fusion should work."""
        audio_emotion = {"joy": 0.5, "sadness": 0.2, "neutral": 0.3}
        result = fuse_emotions_trimodal(
            emotion_scores_text, emotion_scores_image, audio_emotion
        )
        assert result["label"] == "joy"


# -----------------------------------------------------------------------
# Test: Adaptive Confidence-Weighted Fusion
# -----------------------------------------------------------------------
class TestAdaptiveFusion:
    def test_basic_adaptive_fusion(
        self, text_scores_positive, image_scores_positive
    ):
        """Adaptive fusion should work with basic inputs."""
        result = fuse_sentiment_adaptive(
            text_scores_positive, image_scores_positive
        )
        assert result["label"] == "Positive"
        assert "confidences" in result
        assert "weights" in result
        assert result["fusion_method"] == "adaptive"

    def test_confident_modality_gets_higher_weight(
        self, text_scores_confident, image_scores_uncertain
    ):
        """Confident modality should receive higher effective weight."""
        result = fuse_sentiment_adaptive(
            text_scores_confident, image_scores_uncertain
        )
        # Text is 95% confident, image is 40% confident
        # Text should get much higher weight than fixed 70%
        assert result["weights"]["text"] > 0.8
        assert result["confidences"]["text"] > result["confidences"]["image"]

    def test_adaptive_vs_fixed_different_results(
        self, text_scores_confident, image_scores_uncertain
    ):
        """Adaptive should give different results than fixed when confidences differ."""
        fixed_result = fuse_sentiment(
            text_scores_confident, image_scores_uncertain
        )
        adaptive_result = fuse_sentiment_adaptive(
            text_scores_confident, image_scores_uncertain
        )
        # Adaptive should give higher positive score because it trusts text more
        assert adaptive_result["scores"]["Positive"] > fixed_result["scores"]["Positive"]

    def test_equal_confidence_similar_to_base_weights(
        self, text_scores_positive, image_scores_positive
    ):
        """When confidences are similar, weights should be close to base weights."""
        result = fuse_sentiment_adaptive(
            text_scores_positive, image_scores_positive,
            base_text_weight=0.6, base_image_weight=0.4
        )
        # With similar confidences (0.8 vs 0.6), ratio should be preserved roughly
        text_weight = result["weights"]["text"]
        image_weight = result["weights"]["image"]
        ratio = text_weight / image_weight
        expected_ratio = (0.6 * 0.8) / (0.4 * 0.6)  # ~2.0
        assert abs(ratio - expected_ratio) < 0.1

    def test_entropy_based_fusion(
        self, text_scores_confident, image_scores_uncertain
    ):
        """Entropy-based fusion should work and be more aggressive."""
        max_result = fuse_sentiment_adaptive(
            text_scores_confident, image_scores_uncertain,
            confidence_method=FUSION_CONFIDENCE
        )
        entropy_result = fuse_sentiment_adaptive(
            text_scores_confident, image_scores_uncertain,
            confidence_method=FUSION_ENTROPY
        )
        # Entropy should give text even higher weight (more separating power)
        assert entropy_result["weights"]["text"] >= max_result["weights"]["text"]

    def test_trimodal_adaptive(
        self, text_scores_positive, image_scores_positive, audio_scores_positive
    ):
        """Adaptive fusion should work with three modalities."""
        result = fuse_sentiment_adaptive(
            text_scores_positive, image_scores_positive, audio_scores_positive
        )
        assert len(result["modalities_used"]) == 3
        assert len(result["confidences"]) == 3
        assert len(result["weights"]) == 3

    def test_emotion_adaptive(self, emotion_scores_text, emotion_scores_image):
        """Adaptive emotion fusion should work correctly."""
        result = fuse_emotions_adaptive(emotion_scores_text, emotion_scores_image)
        assert result["label"] == "joy"
        assert "confidences" in result

    def test_zero_confidence_fallback(self):
        """Should handle zero confidence gracefully (equal weights fallback)."""
        # All zeros - this is an edge case
        text = {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0}
        image = {"Positive": 0.0, "Neutral": 0.0, "Negative": 0.0}
        result = fuse_sentiment_adaptive(text, image)
        # Should not crash, should use equal weights
        assert "label" in result


# -----------------------------------------------------------------------
# Test: Unified Interface
# -----------------------------------------------------------------------
class TestUnifiedInterface:
    def test_fixed_strategy(
        self, text_scores_positive, image_scores_positive
    ):
        """Unified interface with fixed strategy should match original function."""
        unified = fuse_multimodal(
            text_scores_positive, image_scores_positive,
            fusion_strategy=FUSION_FIXED
        )
        original = fuse_sentiment_trimodal(
            text_scores_positive, image_scores_positive
        )
        assert unified["label"] == original["label"]

    def test_confidence_strategy(
        self, text_scores_positive, image_scores_positive
    ):
        """Unified interface with confidence strategy should match adaptive."""
        unified = fuse_multimodal(
            text_scores_positive, image_scores_positive,
            fusion_strategy=FUSION_CONFIDENCE
        )
        adaptive = fuse_sentiment_adaptive(
            text_scores_positive, image_scores_positive
        )
        assert unified["label"] == adaptive["label"]
        assert unified["fusion_method"] == "adaptive"

    def test_emotion_type(self, emotion_scores_text, emotion_scores_image):
        """Unified interface should handle emotion type."""
        result = fuse_multimodal(
            emotion_scores_text, emotion_scores_image,
            score_type="emotion"
        )
        assert result["label"] == "joy"


# -----------------------------------------------------------------------
# Test: Mathematical Correctness
# -----------------------------------------------------------------------
class TestMathematicalCorrectness:
    def test_weighted_average_calculation(self):
        """Verify weighted average is computed correctly."""
        text = {"Positive": 0.8, "Neutral": 0.1, "Negative": 0.1}
        image = {"Positive": 0.6, "Neutral": 0.2, "Negative": 0.2}

        result = fuse_sentiment(text, image, text_weight=0.7, image_weight=0.3)

        # Manual calculation: 0.8*0.7 + 0.6*0.3 = 0.56 + 0.18 = 0.74
        # After normalization, should still be dominant
        expected_positive = (0.8 * 0.7 + 0.6 * 0.3)
        expected_neutral = (0.1 * 0.7 + 0.2 * 0.3)
        expected_negative = (0.1 * 0.7 + 0.2 * 0.3)
        total = expected_positive + expected_neutral + expected_negative

        assert abs(result["scores"]["Positive"] - expected_positive / total) < 0.01

    def test_adaptive_weight_calculation(self):
        """Verify adaptive weights are computed correctly."""
        text = {"Positive": 0.9, "Neutral": 0.05, "Negative": 0.05}  # conf = 0.9
        image = {"Positive": 0.5, "Neutral": 0.3, "Negative": 0.2}   # conf = 0.5

        result = fuse_sentiment_adaptive(
            text, image,
            base_text_weight=0.6, base_image_weight=0.4
        )

        # Effective weights: 0.6*0.9=0.54, 0.4*0.5=0.2
        # Total: 0.74
        # Normalized: text=0.54/0.74=0.73, image=0.2/0.74=0.27
        expected_text_weight = (0.6 * 0.9) / ((0.6 * 0.9) + (0.4 * 0.5))

        assert abs(result["weights"]["text"] - expected_text_weight) < 0.01


# -----------------------------------------------------------------------
# Test: Edge Cases
# -----------------------------------------------------------------------
class TestEdgeCases:
    def test_single_class_text(self):
        """Should handle single dominant class."""
        text = {"Positive": 1.0, "Neutral": 0.0, "Negative": 0.0}
        image = {"Positive": 0.5, "Neutral": 0.3, "Negative": 0.2}
        result = fuse_sentiment(text, image)
        assert result["label"] == "Positive"

    def test_mismatched_labels(self):
        """Should handle different label sets."""
        text = {"Positive": 0.8, "Neutral": 0.2}  # Missing Negative
        image = {"Positive": 0.5, "Negative": 0.5}  # Missing Neutral
        result = fuse_sentiment(text, image)
        # Should include all labels from both
        assert "Positive" in result["scores"]
        assert "Neutral" in result["scores"]
        assert "Negative" in result["scores"]

    def test_very_small_probabilities(self):
        """Should handle very small probabilities without numerical issues."""
        text = {"A": 0.999999, "B": 0.000001}
        image = {"A": 0.999999, "B": 0.000001}
        result = fuse_sentiment(text, image)
        assert result["label"] == "A"
        # Should not have NaN or inf
        assert all(not math.isnan(v) for v in result["scores"].values())
        assert all(not math.isinf(v) for v in result["scores"].values())

    def test_many_classes(self):
        """Should handle many classes efficiently."""
        text = {f"class_{i}": 1.0 / 100 for i in range(100)}
        text["class_0"] = 0.5  # Make one dominant
        image = {f"class_{i}": 1.0 / 100 for i in range(100)}

        result = fuse_sentiment(text, image)
        assert result["label"] == "class_0"


# -----------------------------------------------------------------------
# Run tests directly
# -----------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
