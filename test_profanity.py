"""Quick test: context-aware profanity normalization end-to-end."""
from src.normalizer import normalize_text
from src.text_sentiment import predict_sentiment
from src.emotion_detection import predict_emotions

cases = [
    "this shit lit af!",
    "this product is shit, how did they even sell 1 unit!?",
    "I feel like shit today",
    "oh shit that concert was the shit!!",
    "shitty service, crappy food",
    "damn this weather is shit",
    "that movie was damn good",
    "what the hell is wrong with this app",
]

for text in cases:
    norm = normalize_text(text)
    sent = predict_sentiment(norm)
    emo  = predict_emotions(norm)
    label = sent["label"]
    score = sent["score"]
    elabel = emo["label"]
    escore = emo["score"]
    print(f"INPUT  : {text}")
    print(f"NORMAL : {norm}")
    print(f"SENT   : {label} ({score:.1%})")
    print(f"EMOTION: {elabel} ({escore:.1%})")
    print("-" * 65)
