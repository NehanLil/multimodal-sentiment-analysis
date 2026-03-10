"""Test the exact user input that was problematic."""
from src.normalizer import normalize_text
from src.text_sentiment import predict_sentiment
from src.emotion_detection import predict_emotions

text = "tbh, idk how to even feel about this, holey shit!"
norm = normalize_text(text)
sent = predict_sentiment(norm)
emo  = predict_emotions(norm)

print(f"INPUT  : {text}")
print(f"NORMAL : {norm}")
print(f"SENT   : {sent['label']} ({sent['score']:.1%})")
print(f"EMOTION: {emo['label']} ({emo['score']:.1%})")
print()
print("All sentiment scores:")
for k, v in sent["scores"].items():
    print(f"  {k}: {v:.1%}")
print("All emotion scores:")
for k, v in sorted(emo["scores"].items(), key=lambda x: -x[1]):
    print(f"  {k}: {v:.1%}")
