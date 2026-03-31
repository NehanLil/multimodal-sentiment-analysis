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
def caption_image(image: Image.Image, max_length: int = 50) -> str:
    """
    Generate a text description of the image using BLIP.

    Args:
        image: A PIL Image object.
        max_length: Maximum length of generated caption.

    Returns:
        A string describing the image content.

    Example:
        >>> img = Image.open("beach.jpg")
        >>> caption = caption_image(img)
        >>> print(caption)  # "a beach with waves and a sunset"
    """
    processor, model = _load_model()

    # Ensure image is RGB
    if image.mode != "RGB":
        image = image.convert("RGB")

    # Process image with prompt that encourages emotion-descriptive captions
    # "the people in this photo are" → "the people in this photo are laughing and having fun"
    inputs = processor(image, text="the people in this photo are", return_tensors="pt")

    # Generate caption
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_length=max_length,
            num_beams=4,  # Beam search for better quality
            early_stopping=True,
        )

    # Decode to text
    caption = processor.decode(output[0], skip_special_tokens=True)

    # Transform descriptive caption to emotional expression for sentiment model
    # The tweet-trained model needs expressive language, not factual descriptions
    caption = _enhance_caption_for_sentiment(caption)

    return caption


def _enhance_caption_for_sentiment(caption: str) -> str:
    """
    Transform factual image descriptions into emotional expressions.

    The sentiment model is trained on tweets (expressive language), but BLIP
    generates factual descriptions. This bridges the gap.

    Examples:
        "the people in this photo are laughing" → "people laughing, so happy and joyful!"
        "a dog running in a field" → "a dog running in a field, looks so happy!"
    """
    caption_lower = caption.lower()

    # Positive emotion indicators
    positive_words = ["laughing", "smiling", "happy", "celebrating", "hugging",
                      "playing", "dancing", "cheering", "excited", "joy"]
    # Negative emotion indicators
    negative_words = ["crying", "sad", "angry", "upset", "alone", "lonely",
                      "broken", "destroyed", "hurt", "pain", "tears"]

    # Check for positive indicators
    for word in positive_words:
        if word in caption_lower:
            return f"{caption}, so happy and joyful!"

    # Check for negative indicators
    for word in negative_words:
        if word in caption_lower:
            return f"{caption}, feeling sad and upset"

    # No clear emotion detected, return as-is
    return caption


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
          - "caption": The generated image description

    Example:
        >>> from PIL import Image
        >>> img = Image.open("happy_photo.jpg")
        >>> result = predict_image_sentiment(img)
        >>> print(result["caption"])  # "a family smiling at the camera"
        >>> print(result["label"])    # "Positive"
    """
    # Generate caption
    caption = caption_image(image)

    # Analyze caption sentiment
    sentiment = predict_sentiment(caption)

    return {
        "label": sentiment["label"],
        "score": sentiment["score"],
        "scores": sentiment["scores"],
        "caption": caption,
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
          - "caption": The generated image description

    Example:
        >>> img = Image.open("sad_photo.jpg")
        >>> result = predict_image_emotions(img)
        >>> print(result["caption"])  # "a person crying alone"
        >>> print(result["label"])    # "sadness"
    """
    # Generate caption
    caption = caption_image(image)

    # Analyze caption emotions
    emotions = predict_emotions(caption)

    return {
        "label": emotions["label"],
        "score": emotions["score"],
        "scores": emotions["scores"],
        "emoji": emotions["emoji"],
        "caption": caption,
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
            caption = caption_image(img)
            print(f"  Caption: \"{caption}\"")

            # Test sentiment
            sentiment = predict_image_sentiment(img)
            print(f"  Sentiment: {sentiment['label']} ({sentiment['score']:.2%})")

            # Test emotions
            emotions = predict_image_emotions(img)
            print(f"  Emotion: {emotions['emoji']} {emotions['label']} ({emotions['score']:.2%})")

        except Exception as e:
            print(f"  Error: {e}")
