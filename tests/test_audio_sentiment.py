"""
Unit Tests for Audio Sentiment Module
======================================
Tests the speech emotion recognition functions.
Run with:  python -m pytest tests/test_audio_sentiment.py -v

Note: Some tests require the HuBERT model to be downloaded.
      Mark slow tests with @pytest.mark.slow
"""

import sys
import os
import numpy as np
import pytest

# Add project root to path so we can import src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.audio_sentiment import (
    AudioProcessingError,
    load_audio_from_bytes,
    predict_audio_emotion,
    predict_audio_sentiment,
    get_mapped_emotion_scores,
    AUDIO_EMOTIONS,
    EMOTION_MAPPING,
    AUDIO_EMOTION_EMOJI,
)


# -----------------------------------------------------------------------
# Test: Module Constants
# -----------------------------------------------------------------------
class TestModuleConstants:
    def test_audio_emotions_defined(self):
        """Check that emotion labels are defined."""
        assert len(AUDIO_EMOTIONS) == 4
        assert "neutral" in AUDIO_EMOTIONS
        assert "happy" in AUDIO_EMOTIONS
        assert "angry" in AUDIO_EMOTIONS
        assert "sad" in AUDIO_EMOTIONS

    def test_emotion_mapping_complete(self):
        """All audio emotions should map to text emotion labels."""
        for audio_emo in AUDIO_EMOTIONS:
            assert audio_emo in EMOTION_MAPPING

    def test_emotion_emoji_complete(self):
        """All audio emotions should have emoji."""
        for audio_emo in AUDIO_EMOTIONS:
            assert audio_emo in AUDIO_EMOTION_EMOJI


# -----------------------------------------------------------------------
# Test: Error Handling
# -----------------------------------------------------------------------
class TestErrorHandling:
    def test_empty_bytes_raises_error(self):
        """Empty audio bytes should raise AudioProcessingError."""
        with pytest.raises(AudioProcessingError):
            load_audio_from_bytes(b"")

    def test_invalid_bytes_raises_error(self):
        """Invalid audio data should raise AudioProcessingError."""
        with pytest.raises(AudioProcessingError):
            load_audio_from_bytes(b"not valid audio data")

    def test_audio_processing_error_is_exception(self):
        """AudioProcessingError should be a proper exception."""
        assert issubclass(AudioProcessingError, Exception)
        error = AudioProcessingError("test message")
        assert "test message" in str(error)


# -----------------------------------------------------------------------
# Test: Audio Loading with Synthetic Data
# -----------------------------------------------------------------------
class TestAudioLoading:
    def test_load_valid_wav_bytes(self):
        """Test loading valid WAV audio bytes."""
        import io
        import soundfile as sf

        # Create a synthetic audio signal (1 second of sine wave)
        sample_rate = 16000
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
        audio_data = 0.5 * np.sin(2 * np.pi * 440 * t)  # 440 Hz sine wave

        # Write to bytes
        buffer = io.BytesIO()
        sf.write(buffer, audio_data, sample_rate, format="WAV")
        audio_bytes = buffer.getvalue()

        # Test loading
        result = load_audio_from_bytes(audio_bytes)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float32
        assert len(result) > 0

    def test_load_stereo_converts_to_mono(self):
        """Stereo audio should be converted to mono."""
        import io
        import soundfile as sf

        sample_rate = 16000
        duration = 0.5
        samples = int(sample_rate * duration)
        # Create stereo audio (2 channels)
        stereo_data = np.random.randn(samples, 2).astype(np.float32) * 0.1

        buffer = io.BytesIO()
        sf.write(buffer, stereo_data, sample_rate, format="WAV")
        audio_bytes = buffer.getvalue()

        result = load_audio_from_bytes(audio_bytes)
        # Should be 1D (mono)
        assert len(result.shape) == 1

    def test_resampling_to_16khz(self):
        """Audio should be resampled to 16kHz."""
        import io
        import soundfile as sf

        # Create audio at 44.1kHz
        original_sr = 44100
        duration = 0.5
        samples = int(original_sr * duration)
        audio_data = np.random.randn(samples).astype(np.float32) * 0.1

        buffer = io.BytesIO()
        sf.write(buffer, audio_data, original_sr, format="WAV")
        audio_bytes = buffer.getvalue()

        result = load_audio_from_bytes(audio_bytes, target_sr=16000)
        # Length should be approximately duration * target_sr
        expected_length = int(duration * 16000)
        assert abs(len(result) - expected_length) < 100  # Allow some tolerance

    def test_too_short_audio_raises_error(self):
        """Audio shorter than 0.1s should raise error."""
        import io
        import soundfile as sf

        # Create very short audio (0.05 seconds)
        sample_rate = 16000
        duration = 0.05  # Below minimum
        samples = int(sample_rate * duration)
        audio_data = np.random.randn(samples).astype(np.float32) * 0.1

        buffer = io.BytesIO()
        sf.write(buffer, audio_data, sample_rate, format="WAV")
        audio_bytes = buffer.getvalue()

        with pytest.raises(AudioProcessingError) as exc_info:
            load_audio_from_bytes(audio_bytes)
        assert "too short" in str(exc_info.value).lower()


# -----------------------------------------------------------------------
# Test: Emotion Mapping
# -----------------------------------------------------------------------
class TestEmotionMapping:
    def test_get_mapped_emotion_scores_structure(self):
        """Test that mapped scores have correct structure."""
        # Simulate an audio result
        audio_result = {
            "label": "happy",
            "score": 0.8,
            "scores": {
                "happy": 0.8,
                "neutral": 0.1,
                "angry": 0.05,
                "sad": 0.05,
            },
        }

        mapped = get_mapped_emotion_scores(audio_result)

        # Should have all 7 text emotion labels
        expected_labels = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
        assert all(label in mapped for label in expected_labels)

        # Scores should sum to 1
        total = sum(mapped.values())
        assert abs(total - 1.0) < 0.01

    def test_mapping_happy_to_joy(self):
        """Happy should map to joy."""
        audio_result = {
            "scores": {"happy": 0.9, "neutral": 0.05, "angry": 0.03, "sad": 0.02}
        }
        mapped = get_mapped_emotion_scores(audio_result)
        # Joy should be the highest (derived from happy)
        assert mapped["joy"] > mapped["anger"]
        assert mapped["joy"] > mapped["sadness"]

    def test_mapping_sad_to_sadness(self):
        """Sad should map to sadness."""
        audio_result = {
            "scores": {"happy": 0.1, "neutral": 0.1, "angry": 0.1, "sad": 0.7}
        }
        mapped = get_mapped_emotion_scores(audio_result)
        assert mapped["sadness"] > mapped["joy"]


# -----------------------------------------------------------------------
# Test: Integration Tests (require model - marked slow)
# -----------------------------------------------------------------------
@pytest.mark.slow
class TestModelIntegration:
    """These tests require the actual HuBERT model to be loaded."""

    @pytest.fixture
    def sample_audio(self):
        """Generate a simple test audio signal."""
        sample_rate = 16000
        duration = 2.0  # 2 seconds
        t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
        # Mix of frequencies to simulate speech-like audio
        audio = 0.3 * np.sin(2 * np.pi * 200 * t) + 0.2 * np.sin(2 * np.pi * 400 * t)
        # Add some noise
        audio += 0.1 * np.random.randn(len(audio)).astype(np.float32)
        return audio

    def test_predict_emotion_returns_valid_structure(self, sample_audio):
        """Test that emotion prediction returns expected structure."""
        result = predict_audio_emotion(sample_audio)

        assert "label" in result
        assert "score" in result
        assert "scores" in result
        assert "mapped_label" in result
        assert "model" in result

        assert result["label"] in AUDIO_EMOTIONS
        assert 0 <= result["score"] <= 1
        assert len(result["scores"]) == 4

    def test_predict_sentiment_returns_valid_structure(self, sample_audio):
        """Test that sentiment prediction returns expected structure."""
        result = predict_audio_sentiment(sample_audio)

        assert "label" in result
        assert "score" in result
        assert "scores" in result
        assert "derived_from" in result

        assert result["label"] in ["Positive", "Neutral", "Negative"]
        assert 0 <= result["score"] <= 1
        assert sum(result["scores"].values()) - 1.0 < 0.01

    def test_predict_from_bytes(self, sample_audio):
        """Test prediction from audio bytes."""
        import io
        import soundfile as sf

        buffer = io.BytesIO()
        sf.write(buffer, sample_audio, 16000, format="WAV")
        audio_bytes = buffer.getvalue()

        result = predict_audio_emotion(audio_bytes)
        assert result["label"] in AUDIO_EMOTIONS


# -----------------------------------------------------------------------
# Run tests directly
# -----------------------------------------------------------------------
if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "not slow"])
