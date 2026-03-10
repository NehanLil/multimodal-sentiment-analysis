"""
Image Sentiment Module (CLIP Zero-Shot)
========================================
Uses OpenAI's CLIP model to estimate sentiment from images without any training.

How it works (Zero-Shot Classification):
  1. We define text prompts describing each sentiment/emotion
     e.g. "a photo that expresses happiness and joy"
  2. CLIP encodes both the image and each text prompt into the same
     embedding space
  3. We compute similarity scores between the image and each text prompt
  4. The highest-scoring prompt determines the image's sentiment

This approach requires NO training — we leverage CLIP's pre-trained ability
to understand the relationship between images and text descriptions.

Model: openai/clip-vit-base-patch32  (lightweight, CPU-friendly)
Reference: https://huggingface.co/openai/clip-vit-base-patch32
"""

import torch
import numpy as np
from PIL import Image
from transformers import CLIPModel, CLIPTokenizer, CLIPImageProcessor


# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------
MODEL_NAME = "openai/clip-vit-base-patch32"

print(f"[ImageSentiment] Loading model: {MODEL_NAME} ...")
_model = CLIPModel.from_pretrained(MODEL_NAME)
_tokenizer = CLIPTokenizer.from_pretrained(MODEL_NAME)
_image_processor = CLIPImageProcessor.from_pretrained(MODEL_NAME)
print("[ImageSentiment] Model loaded successfully.")


# ---------------------------------------------------------------------------
# Sentiment and Emotion Prompt Templates
# ---------------------------------------------------------------------------

# For SENTIMENT (Positive / Neutral / Negative):
# We use descriptive prompts so CLIP can match image content to sentiment.
SENTIMENT_PROMPTS = {
    "Positive": [
        "a photo expressing happiness and joy",
        "a cheerful and uplifting image",
        "a photo of something pleasant and positive",
    ],
    "Neutral": [
        "a neutral and ordinary photo",
        "a plain everyday image with no strong emotion",
        "a calm and unremarkable photograph",
    ],
    "Negative": [
        "a photo expressing sadness or anger",
        "a depressing or disturbing image",
        "a photo of something unpleasant or negative",
    ],
}

# For EMOTIONS (aligned with the text emotion model's categories):
EMOTION_PROMPTS = {
    "joy": "a photo expressing happiness, joy, and delight",
    "sadness": "a photo expressing sadness, grief, and sorrow",
    "anger": "a photo expressing anger, rage, and frustration",
    "fear": "a photo expressing fear, horror, and anxiety",
    "surprise": "a photo expressing surprise, shock, and astonishment",
    "disgust": "a photo expressing disgust and revulsion",
    "neutral": "a neutral, calm, and ordinary photograph",
}


# ---------------------------------------------------------------------------
# Sentiment from Image
# ---------------------------------------------------------------------------
def predict_image_sentiment(image: Image.Image) -> dict:
    """
    Predict sentiment from an image using CLIP zero-shot classification.

    Args:
        image: A PIL Image object.

    Returns:
        A dictionary with:
          - "label": Predicted sentiment (Positive/Neutral/Negative)
          - "score": Confidence score for the predicted label
          - "scores": Dict of sentiment → score
                      e.g. {"Positive": 0.65, "Neutral": 0.25, "Negative": 0.10}

    Example:
        >>> from PIL import Image
        >>> img = Image.open("happy_photo.jpg")
        >>> result = predict_image_sentiment(img)
        >>> print(result["label"])  # "Positive"
    """
    # Collect all prompts and track which sentiment each belongs to
    all_prompts = []
    prompt_labels = []
    for label, prompts in SENTIMENT_PROMPTS.items():
        for prompt in prompts:
            all_prompts.append(prompt)
            prompt_labels.append(label)

    # Process image and text separately, then feed to CLIP
    text_inputs = _tokenizer(all_prompts, return_tensors="pt", padding=True, truncation=True)
    image_inputs = _image_processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = _model(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs["attention_mask"],
            pixel_values=image_inputs["pixel_values"],
        )

    # Get similarity scores (image vs each text prompt)
    logits = outputs.logits_per_image[0]  # Shape: (num_prompts,)
    probs = logits.softmax(dim=0).numpy()

    # Aggregate scores for each sentiment (average over multiple prompts)
    sentiment_scores = {}
    for label in SENTIMENT_PROMPTS:
        indices = [i for i, l in enumerate(prompt_labels) if l == label]
        sentiment_scores[label] = round(float(sum(probs[i] for i in indices) / len(indices)), 4)

    # Normalize so they sum to 1
    total = sum(sentiment_scores.values())
    for label in sentiment_scores:
        sentiment_scores[label] = round(sentiment_scores[label] / total, 4)

    # Find the best label
    best_label = max(sentiment_scores, key=sentiment_scores.get)
    best_score = sentiment_scores[best_label]

    return {
        "label": best_label,
        "score": best_score,
        "scores": sentiment_scores,
    }


# ---------------------------------------------------------------------------
# Emotions from Image
# ---------------------------------------------------------------------------
def predict_image_emotions(image: Image.Image) -> dict:
    """
    Predict emotions from an image using CLIP zero-shot classification.

    Args:
        image: A PIL Image object.

    Returns:
        A dictionary with:
          - "label": Dominant emotion (joy/sadness/anger/fear/surprise/disgust/neutral)
          - "score": Confidence of the dominant emotion
          - "scores": Dict of emotion → score

    Example:
        >>> img = Image.open("sad_photo.jpg")
        >>> result = predict_image_emotions(img)
        >>> print(result["label"])  # "sadness"
    """
    prompts = list(EMOTION_PROMPTS.values())
    labels = list(EMOTION_PROMPTS.keys())

    text_inputs = _tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
    image_inputs = _image_processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = _model(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs["attention_mask"],
            pixel_values=image_inputs["pixel_values"],
        )

    logits = outputs.logits_per_image[0]
    probs = logits.softmax(dim=0).numpy()

    # Build scores dictionary
    scores_dict = {}
    for i, label in enumerate(labels):
        scores_dict[label] = round(float(probs[i]), 4)

    best_label = max(scores_dict, key=scores_dict.get)
    best_score = scores_dict[best_label]

    return {
        "label": best_label,
        "score": best_score,
        "scores": scores_dict,
    }


# ---------------------------------------------------------------------------
# Quick test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import requests
    from io import BytesIO

    # Test with a sample image from the internet
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"
    print(f"Testing with image: {url}")
    response = requests.get(url)
    img = Image.open(BytesIO(response.content))

    sentiment = predict_image_sentiment(img)
    print(f"  Sentiment: {sentiment['label']} ({sentiment['score']:.2%})")
    print(f"  All scores: {sentiment['scores']}")

    emotions = predict_image_emotions(img)
    print(f"  Emotion: {emotions['label']} ({emotions['score']:.2%})")
    print(f"  All scores: {emotions['scores']}")
