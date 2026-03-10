"""
Full Pipeline Integration Test
================================
Tests the complete flow: normalize → analyze → fuse.
Run this to verify everything works together.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))


def test_text_only():
    """Test the text-only pipeline."""
    from src.normalizer import normalize_text
    from src.text_sentiment import predict_sentiment
    from src.emotion_detection import predict_emotions

    # Step 1: Normalize
    raw = "OMG 😂😂 this is sooo funny lol #BestDayEver @john"
    normalized = normalize_text(raw)
    print(f"Raw:        {raw}")
    print(f"Normalized: {normalized}")
    print()

    # Step 2: Sentiment
    sentiment = predict_sentiment(normalized)
    print(f"Sentiment:  {sentiment['label']} ({sentiment['score']:.2%})")
    print(f"  Scores:   {sentiment['scores']}")
    print()

    # Step 3: Emotion
    emotions = predict_emotions(normalized)
    print(f"Emotion:    {emotions['emoji']} {emotions['label']} ({emotions['score']:.2%})")
    print(f"  Scores:   {emotions['scores']}")
    print()
    print("=" * 60)
    print()


def test_multimodal():
    """Test the multimodal pipeline with a sample image."""
    from src.normalizer import normalize_text
    from src.text_sentiment import predict_sentiment
    from src.emotion_detection import predict_emotions
    from src.image_sentiment import predict_image_sentiment, predict_image_emotions
    from src.fusion import fuse_sentiment, fuse_emotions
    from PIL import Image
    import requests
    from io import BytesIO

    # Input
    raw_text = "Look at this beautiful sunset! So gorgeous 🌅😍 #Nature"
    url = "http://images.cocodataset.org/val2017/000000039769.jpg"

    # Step 1: Normalize
    normalized = normalize_text(raw_text)
    print(f"Raw text:        {raw_text}")
    print(f"Normalized text: {normalized}")
    print()

    # Step 2: Text analysis
    text_sent = predict_sentiment(normalized)
    text_emo = predict_emotions(normalized)
    print(f"Text Sentiment: {text_sent['label']} ({text_sent['score']:.2%})")
    print(f"Text Emotion:   {text_emo['emoji']} {text_emo['label']} ({text_emo['score']:.2%})")
    print()

    # Step 3: Image analysis
    print(f"Loading image from: {url}")
    response = requests.get(url)
    img = Image.open(BytesIO(response.content))
    img_sent = predict_image_sentiment(img)
    img_emo = predict_image_emotions(img)
    print(f"Image Sentiment: {img_sent['label']} ({img_sent['score']:.2%})")
    print(f"Image Emotion:   {img_emo['label']} ({img_emo['score']:.2%})")
    print()

    # Step 4: Fusion
    fused_sent = fuse_sentiment(text_sent["scores"], img_sent["scores"])
    fused_emo = fuse_emotions(text_emo["scores"], img_emo["scores"])
    print(f"FUSED Sentiment: {fused_sent['label']} ({fused_sent['score']:.2%})")
    print(f"  Scores: {fused_sent['scores']}")
    print(f"FUSED Emotion:   {fused_emo['label']} ({fused_emo['score']:.2%})")
    print(f"  Scores: {fused_emo['scores']}")
    print()


if __name__ == "__main__":
    print("=" * 60)
    print("  FULL PIPELINE TEST — Text Only")
    print("=" * 60)
    test_text_only()

    print("=" * 60)
    print("  FULL PIPELINE TEST — Multimodal (Text + Image)")
    print("=" * 60)
    test_multimodal()

    print("✅ All pipeline tests completed successfully!")
