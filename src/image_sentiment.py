"""
Image Sentiment Module (BLIP Captioning)
=========================================
Uses Salesforce's BLIP model to generate image captions, then analyzes
the caption with our text sentiment/emotion models.

How it works:
  ┌───────────┐      ┌──────────┐      ┌───────────────┐
  │   Image   │ ───► │   BLIP   │ ───► │ "A family     │
  └───────────┘      │ Caption  │      │  playing in   │
                     └──────────┘      │  the park"    │
                                       └───────┬───────┘
                                               │
                                               ▼
                     ┌─────────────────────────────────────┐
                     │  Text Sentiment / Emotion Models    │
                     │  (RoBERTa / DistilRoBERTa)          │
                     └─────────────────────────────────────┘
                                               │
                                               ▼
                     ┌─────────────────────────────────────┐
                     │  Sentiment: Positive (0.89)         │
                     │  Emotion: joy (0.76)                │
                     └─────────────────────────────────────┘

Why BLIP instead of CLIP?
  - BLIP generates natural language descriptions of images
  - We can then use our well-tuned text models for sentiment/emotion
  - Each model does what it's best at
  - More interpretable: users see what the model "sees"

Model: Salesforce/blip-image-captioning-base
Reference: https://huggingface.co/Salesforce/blip-image-captioning-base
"""

import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration

# Import text models for analyzing captions
from src.text_sentiment import predict_sentiment
from src.emotion_detection import predict_emotions


# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "Salesforce/blip-image-captioning-base"

# Cache for lazy loading
_processor = None
_model = None


def _load_model():
    """Lazy load the BLIP model and processor."""
    global _processor, _model

    if _model is None:
        print(f"[ImageSentiment] Loading model: {MODEL_NAME} ...")
        _processor = BlipProcessor.from_pretrained(MODEL_NAME)
        _model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)
        print("[ImageSentiment] Model loaded successfully.")

    return _processor, _model


# ---------------------------------------------------------------------------
# Image Captioning
# ---------------------------------------------------------------------------
def caption_image(image: Image.Image, max_length: int = 50) -> tuple:
    """
    Generate a text description of the image using BLIP.

    Args:
        image: A PIL Image object.
        max_length: Maximum length of generated caption.

    Returns:
        Tuple of (enhanced_caption, raw_caption, confidence)
        - enhanced_caption: Caption with sentiment-enhancing language
        - raw_caption: Original BLIP caption
        - confidence: Estimated confidence in sentiment signal (0.0-1.0)

    Example:
        >>> img = Image.open("beach.jpg")
        >>> enhanced, raw, conf = caption_image(img)
        >>> print(raw)  # "a beach with waves and a sunset"
    """
    processor, model = _load_model()

    # Ensure image is RGB
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Use unconditional captioning - let BLIP describe what's actually there
    # Previous "the people in this photo are" prompt caused hallucinations
    inputs = processor(image, return_tensors="pt")

    # Generate caption
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,  # Beam search for better quality
            early_stopping=True,
        )

    # Decode to text
    raw_caption = processor.decode(output[0], skip_special_tokens=True)

    # Transform descriptive caption to emotional expression for sentiment model
    enhanced_caption, confidence = _enhance_caption_for_sentiment(raw_caption)

    return enhanced_caption, raw_caption, confidence


def _enhance_caption_for_sentiment(caption: str) -> tuple:
    """
    Transform factual image descriptions into emotional expressions.

    The sentiment model is trained on tweets (expressive language), but BLIP
    generates factual descriptions. This bridges the gap by:
    1. Detecting emotional keywords in the caption
    2. Adding sentiment-appropriate language
    3. Returning a confidence score for the sentiment signal

    Args:
        caption: Raw BLIP caption

    Returns:
        Tuple of (enhanced_caption, confidence)
        - confidence: 0.0-1.0 indicating how strong the sentiment signal is

    Examples:
        "a person holding a broken phone" → ("broken phone, frustrating and disappointing", 0.8)
        "a dog sitting on a couch" → ("a dog sitting on a couch", 0.3)
    """
    caption_lower = caption.lower()

    # Sentiment indicators with enhancement phrases and confidence scores
    # Format: keyword -> (enhancement_phrase, confidence, sentiment_hint)
    SENTIMENT_INDICATORS = {
        # Strong positive indicators (high confidence)
        "laughing": ("so happy and joyful!", 0.9, "positive"),
        "smiling": ("looking happy and cheerful!", 0.85, "positive"),
        "celebrating": ("celebrating joyfully!", 0.9, "positive"),
        "cheering": ("cheering with excitement!", 0.85, "positive"),
        "hugging": ("sharing a warm embrace!", 0.8, "positive"),
        "dancing": ("dancing happily!", 0.8, "positive"),
        "beautiful": ("absolutely beautiful!", 0.75, "positive"),
        "gorgeous": ("gorgeous and stunning!", 0.8, "positive"),
        "amazing": ("truly amazing!", 0.85, "positive"),
        "happy": ("feeling happy!", 0.85, "positive"),
        "excited": ("so excited!", 0.85, "positive"),
        "playing": ("having fun playing!", 0.7, "positive"),
        "enjoying": ("really enjoying this!", 0.75, "positive"),
        "love": ("filled with love!", 0.8, "positive"),
        "wedding": ("wonderful celebration!", 0.8, "positive"),
        "party": ("fun party atmosphere!", 0.7, "positive"),
        "sunset": ("beautiful and serene!", 0.6, "positive"),
        "beach": ("relaxing beach vibes!", 0.5, "positive"),

        # Strong negative indicators (high confidence)
        "broken": ("damaged and frustrating!", 0.85, "negative"),
        "damaged": ("damaged and disappointing!", 0.85, "negative"),
        "destroyed": ("completely destroyed, devastating!", 0.9, "negative"),
        "crying": ("feeling sad and upset!", 0.9, "negative"),
        "tears": ("tearful and emotional!", 0.85, "negative"),
        "sad": ("feeling sad!", 0.85, "negative"),
        "angry": ("looking angry and upset!", 0.85, "negative"),
        "abandoned": ("abandoned and desolate!", 0.8, "negative"),
        "dirty": ("dirty and messy, unpleasant!", 0.75, "negative"),
        "mess": ("messy and chaotic!", 0.7, "negative"),
        "trash": ("trashy and disgusting!", 0.8, "negative"),
        "garbage": ("full of garbage, terrible!", 0.8, "negative"),
        "ugly": ("ugly and unpleasant!", 0.75, "negative"),
        "scary": ("scary and frightening!", 0.8, "negative"),
        "dead": ("tragic and sad!", 0.85, "negative"),
        "fight": ("aggressive confrontation!", 0.75, "negative"),
        "accident": ("terrible accident!", 0.85, "negative"),
        "crash": ("devastating crash!", 0.85, "negative"),
        "fire": ("dangerous fire, alarming!", 0.7, "negative"),
        "flood": ("destructive flood!", 0.75, "negative"),
        "storm": ("dangerous storm!", 0.65, "negative"),
        "ruin": ("ruined and destroyed!", 0.85, "negative"),
        "fail": ("failed, disappointing!", 0.8, "negative"),

        # Moderate indicators
        "old": ("old and worn", 0.4, "neutral"),
        "new": ("brand new!", 0.5, "positive"),
        "large": (None, 0.2, "neutral"),
        "small": (None, 0.2, "neutral"),
    }

    # Check for sentiment indicators
    best_match = None
    best_confidence = 0.0

    for keyword, (enhancement, confidence, sentiment) in SENTIMENT_INDICATORS.items():
        if keyword in caption_lower:
            if confidence > best_confidence:
                best_confidence = confidence
                best_match = (enhancement, sentiment)

    # Apply enhancement if found
    if best_match and best_match[0]:
        enhanced = f"{caption}, {best_match[0]}"
        return enhanced, best_confidence
    elif best_match:
        return caption, best_confidence
    else:
        # No clear sentiment signal - low confidence
        return caption, 0.3


# ---------------------------------------------------------------------------
# Sentiment from Image
# ---------------------------------------------------------------------------
def predict_image_sentiment(image: Image.Image) -> dict:
    """
    Predict sentiment from an image using BLIP captioning + text sentiment.

    Args:
        image: A PIL Image object.

    Returns:
        A dictionary with:
          - "label": Predicted sentiment (Positive/Neutral/Negative)
          - "score": Confidence score for the predicted label
          - "scores": Dict of sentiment → score
          - "caption": The enhanced image description
          - "raw_caption": Original BLIP caption
          - "caption_confidence": Confidence in the sentiment signal (0.0-1.0)

    Example:
        >>> from PIL import Image
        >>> img = Image.open("happy_photo.jpg")
        >>> result = predict_image_sentiment(img)
        >>> print(result["raw_caption"])  # "a family smiling at the camera"
        >>> print(result["label"])        # "Positive"
    """
    # Generate caption (returns enhanced, raw, confidence)
    enhanced_caption, raw_caption, caption_confidence = caption_image(image)

    # Analyze caption sentiment
    sentiment = predict_sentiment(enhanced_caption)

    return {
        "label": sentiment["label"],
        "score": sentiment["score"],
        "scores": sentiment["scores"],
        "caption": enhanced_caption,
        "raw_caption": raw_caption,
        "caption_confidence": caption_confidence,
    }


# ---------------------------------------------------------------------------
# Emotions from Image
# ---------------------------------------------------------------------------
def predict_image_emotions(image: Image.Image) -> dict:
    """
    Predict emotions from an image using BLIP captioning + text emotion.

    Args:
        image: A PIL Image object.

    Returns:
        A dictionary with:
          - "label": Dominant emotion (joy/sadness/anger/fear/surprise/disgust/neutral)
          - "score": Confidence of the dominant emotion
          - "scores": Dict of emotion → score
          - "emoji": Emoji for the dominant emotion
          - "caption": The enhanced image description
          - "raw_caption": Original BLIP caption
          - "caption_confidence": Confidence in the emotion signal (0.0-1.0)

    Example:
        >>> img = Image.open("sad_photo.jpg")
        >>> result = predict_image_emotions(img)
        >>> print(result["raw_caption"])  # "a person crying alone"
        >>> print(result["label"])        # "sadness"
    """
    # Generate caption (returns enhanced, raw, confidence)
    enhanced_caption, raw_caption, caption_confidence = caption_image(image)

    # Analyze caption emotions
    emotions = predict_emotions(enhanced_caption)

    return {
        "label": emotions["label"],
        "score": emotions["score"],
        "scores": emotions["scores"],
        "emoji": emotions["emoji"],
        "caption": enhanced_caption,
        "raw_caption": raw_caption,
        "caption_confidence": caption_confidence,
    }


# ---------------------------------------------------------------------------
# Quick test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import requests
    from io import BytesIO

    # Test with sample images
    test_urls = [
        ("Happy image", "https://images.unsplash.com/photo-1529156069898-49953e39b3ac?w=640"),  # Friends laughing
        ("Neutral image", "http://images.cocodataset.org/val2017/000000039769.jpg"),  # Cats on couch
    ]

    for name, url in test_urls:
        print(f"\nTesting: {name}")
        print(f"URL: {url}")
        try:
            response = requests.get(url, timeout=10)
            img = Image.open(BytesIO(response.content))

            # Test captioning
            enhanced, raw, conf = caption_image(img)
            print(f"  Raw caption: \"{raw}\"")
            print(f"  Enhanced:    \"{enhanced}\"")
            print(f"  Caption confidence: {conf:.1%}")

            # Test sentiment
            sentiment = predict_image_sentiment(img)
            print(f"  Sentiment: {sentiment['label']} ({sentiment['score']:.2%})")

            # Test emotions
            emotions = predict_image_emotions(img)
            print(f"  Emotion: {emotions['emoji']} {emotions['label']} ({emotions['score']:.2%})")

        except Exception as e:
            print(f"  Error: {e}")
