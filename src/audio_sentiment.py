"""
Audio Emotion Recognition Module
================================
Speech emotion recognition using a transformer-based model.

This module analyzes the emotional content of speech audio,
detecting emotions from vocal characteristics like tone, pitch,
and speaking patterns.
"""

import torch
import numpy as np
from typing import Dict, Any, Union
from pathlib import Path

# Emotion labels from SUPERB model (IEMOCAP dataset - 4 classes)
AUDIO_EMOTIONS = ["neutral", "happy", "angry", "sad"]

# Map audio emotions to match text emotion labels for fusion
EMOTION_MAPPING = {
    "angry": "anger",
    "happy": "joy",
    "neutral": "neutral",
    "sad": "sadness",
}

# Emoji mapping for audio emotions
AUDIO_EMOTION_EMOJI = {
    "angry": "😠",
    "happy": "😊",
    "neutral": "😐",
    "sad": "😢",
}

# Cache for pipeline
_pipeline = None


def _load_pipeline():
    """Lazy load the audio classification pipeline."""
    global _pipeline

    if _pipeline is None:
        from transformers import pipeline

        # Use the audio classification pipeline with a well-maintained model
        # This model is trained on speech emotion recognition
        _pipeline = pipeline(
            "audio-classification",
            model="superb/hubert-base-superb-er",
            device=-1,  # CPU
        )

    return _pipeline


def load_audio(audio_path: Union[str, Path], target_sr: int = 16000) -> np.ndarray:
    """
    Load an audio file and resample to target sample rate.

    Args:
        audio_path: Path to the audio file (wav, mp3, etc.)
        target_sr: Target sample rate (default 16kHz for Wav2Vec2)

    Returns:
        Audio waveform as numpy array
    """
    import librosa

    # Load audio and resample to 16kHz (required by Wav2Vec2)
    waveform, sr = librosa.load(audio_path, sr=target_sr, mono=True)

    return waveform


class AudioProcessingError(Exception):
    """Raised when audio processing fails."""
    pass


def load_audio_from_bytes(audio_bytes: bytes, target_sr: int = 16000) -> np.ndarray:
    """
    Load audio from bytes (for Streamlit file uploader).

    Args:
        audio_bytes: Raw audio file bytes
        target_sr: Target sample rate

    Returns:
        Audio waveform as numpy array

    Raises:
        AudioProcessingError: If the audio cannot be read or processed
    """
    import librosa
    import soundfile as sf
    import io

    try:
        # Read audio from bytes
        audio_data, sr = sf.read(io.BytesIO(audio_bytes))
    except Exception as e:
        raise AudioProcessingError(f"Failed to read audio file: {e}") from e

    # Validate audio data
    if audio_data is None or len(audio_data) == 0:
        raise AudioProcessingError("Audio file is empty or invalid")

    # Convert to mono if stereo
    if len(audio_data.shape) > 1:
        audio_data = np.mean(audio_data, axis=1)

    # Resample if needed
    try:
        if sr != target_sr:
            audio_data = librosa.resample(audio_data, orig_sr=sr, target_sr=target_sr)
    except Exception as e:
        raise AudioProcessingError(f"Failed to resample audio: {e}") from e

    # Validate minimum duration (at least 0.1 seconds)
    min_samples = int(target_sr * 0.1)
    if len(audio_data) < min_samples:
        raise AudioProcessingError(
            f"Audio too short: {len(audio_data)/target_sr:.2f}s (minimum 0.1s required)"
        )

    return audio_data.astype(np.float32)


def predict_audio_emotion(audio: Union[str, Path, np.ndarray, bytes]) -> Dict[str, Any]:
    """
    Predict emotion from speech audio.

    Args:
        audio: Either a file path, numpy array of audio samples, or raw bytes

    Returns:
        Dict with:
            - label: predicted emotion
            - score: confidence score
            - scores: dict of all emotion scores
            - mapped_label: emotion mapped to text emotion labels

    Raises:
        AudioProcessingError: If audio cannot be loaded or processed
    """
    pipe = _load_pipeline()

    # Load audio if path or bytes provided
    try:
        if isinstance(audio, (str, Path)):
            waveform = load_audio(audio)
        elif isinstance(audio, bytes):
            waveform = load_audio_from_bytes(audio)
        else:
            waveform = audio
    except AudioProcessingError:
        raise
    except Exception as e:
        raise AudioProcessingError(f"Failed to load audio: {e}") from e

    # Ensure float32
    waveform = waveform.astype(np.float32)

    # Run inference through pipeline
    try:
        results = pipe(waveform, top_k=None)
    except Exception as e:
        raise AudioProcessingError(f"Model inference failed: {e}") from e

    # Convert pipeline output to our format
    # Pipeline returns list of {"label": "...", "score": 0.xx}
    scores = {}
    for item in results:
        # SUPERB model uses labels: "neu", "hap", "ang", "sad"
        label = item["label"].lower()
        # Map short labels to full names
        label_map = {
            "ang": "angry",
            "hap": "happy",
            "sad": "sad",
            "neu": "neutral",
        }
        full_label = label_map.get(label, label)
        scores[full_label] = float(item["score"])

    # Get predicted label (highest score)
    label = max(scores, key=scores.get)
    confidence = scores[label]

    # Map to text emotion label for fusion
    mapped_label = EMOTION_MAPPING.get(label, "neutral")

    return {
        "label": label,
        "score": confidence,
        "scores": scores,
        "mapped_label": mapped_label,
        "model": "HuBERT-SUPERB-ER",
    }


def get_mapped_emotion_scores(audio_result: Dict[str, Any]) -> Dict[str, float]:
    """
    Convert audio emotion scores to match text emotion labels for fusion.

    The audio model uses IEMOCAP emotions (4 classes) while the text model uses
    7 classes. This maps and distributes scores appropriately.

    Args:
        audio_result: Result from predict_audio_emotion

    Returns:
        Dict with text-compatible emotion scores
    """
    # Initialize with small values for all text emotions
    text_emotions = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
    mapped_scores = {e: 0.01 for e in text_emotions}  # Small base value

    # Map audio scores to text emotions
    audio_to_text = {
        "angry": "anger",
        "happy": "joy",
        "neutral": "neutral",
        "sad": "sadness",
    }

    for audio_emo, text_emo in audio_to_text.items():
        if audio_emo in audio_result["scores"]:
            mapped_scores[text_emo] = audio_result["scores"][audio_emo]

    # Normalize to ensure sum = 1
    total = sum(mapped_scores.values())
    if total > 0:
        mapped_scores = {k: v / total for k, v in mapped_scores.items()}

    return mapped_scores


def predict_audio_sentiment(audio: Union[str, Path, np.ndarray, bytes]) -> Dict[str, Any]:
    """
    Derive sentiment from audio emotion.

    Since the audio model outputs emotions, we map them to sentiment:
    - Positive: happy
    - Negative: angry, sad
    - Neutral: neutral

    Also includes reliability metrics to detect when the model may not be
    working correctly (e.g., synthetic/TTS audio).

    Args:
        audio: Audio input (path, array, or bytes)

    Returns:
        Dict with sentiment prediction including:
        - label: Predicted sentiment
        - score: Confidence
        - scores: All sentiment scores
        - derived_from: Source emotion
        - reliable: Whether prediction seems reliable
        - reliability_score: 0.0-1.0 reliability estimate
    """
    import math

    emotion_result = predict_audio_emotion(audio)
    scores = emotion_result["scores"]

    # Map 4-class emotions to sentiment
    positive_score = scores.get("happy", 0)
    negative_score = scores.get("angry", 0) + scores.get("sad", 0)
    neutral_score = scores.get("neutral", 0)

    # Normalize
    total = positive_score + negative_score + neutral_score
    if total > 0:
        positive_score /= total
        negative_score /= total
        neutral_score /= total

    sentiment_scores = {
        "Positive": positive_score,
        "Negative": negative_score,
        "Neutral": neutral_score,
    }

    # Get label
    label = max(sentiment_scores, key=sentiment_scores.get)
    confidence = sentiment_scores[label]

    # -------------------------------------------------------------------------
    # Reliability Estimation
    # -------------------------------------------------------------------------
    # The paper describes reliability as normalized entropy, but the actual
    # implementation uses a compound formula:
    #
    # 1. Compute normalized entropy of emotion distribution:
    #    normalized_entropy = H(p) / H_max
    #    where H(p) = -Σ p_i * log(p_i) and H_max = log(n_classes)
    #
    # 2. Binary reliable flag (heuristic):
    #    reliable = NOT (top_score > 0.70 AND normalized_entropy < 0.6)
    #    Rationale: HuBERT on TTS audio tends to predict one class with ~80%
    #
    # 3. Continuous reliability score:
    #    reliability_score = min(1.0, entropy * 1.5) * (1.0 - (top_score - 0.5) * 0.5)
    #    Then clamped to [0.1, 1.0]
    #
    # The scaling by 1.5 and the top_score penalty are empirical adjustments
    # to better separate reliable real audio from unreliable TTS audio.
    # -------------------------------------------------------------------------
    emotion_scores = list(scores.values())
    entropy = -sum(s * math.log(s + 1e-10) for s in emotion_scores)
    max_entropy = math.log(len(emotion_scores))  # Uniform distribution

    # Normalize entropy to 0-1 scale
    normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

    # Binary reliable flag: suspicious if one class dominates with low entropy
    # Typical unreliable pattern: angry=0.80, happy=0.15, sad=0.03, neutral=0.02
    top_score = max(emotion_scores)
    reliable = not (top_score > 0.70 and normalized_entropy < 0.6)

    # Continuous reliability score (compound formula - differs from paper)
    # Higher is more reliable; penalizes very peaked distributions
    reliability_score = min(1.0, normalized_entropy * 1.5) * (1.0 - (top_score - 0.5) * 0.5)
    reliability_score = max(0.1, min(1.0, reliability_score))

    return {
        "label": label,
        "score": confidence,
        "scores": sentiment_scores,
        "derived_from": emotion_result["label"],
        "model": "HuBERT-SUPERB (derived)",
        "reliable": reliable,
        "reliability_score": reliability_score,
        "emotion_entropy": normalized_entropy,
    }
