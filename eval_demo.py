"""Quick evaluation metrics demo - run this to show your professor."""

from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np

# Simulated test set: (text, true_label)
# In real evaluation, you'd use a benchmark dataset like TweetEval
TEST_SAMPLES = [
    ("I love this so much! Best day ever!", "positive"),
    ("This is absolutely terrible, worst experience", "negative"),
    ("Just finished lunch. It was okay.", "neutral"),
    ("OMG sooo happy rn!!! 😍", "positive"),
    ("I hate when this happens smh", "negative"),
    ("The meeting is at 3pm tomorrow", "neutral"),
    ("This made my day, thank you!", "positive"),
    ("Disappointed and frustrated with the service", "negative"),
    ("Weather is cloudy today", "neutral"),
    ("Can't stop smiling, this is amazing!", "positive"),
]

def main():
    print("=" * 60)
    print("EVALUATION METRICS DEMO - Multimodal Sentiment Analysis")
    print("=" * 60)

    # Import your model
    print("\nLoading model...")
    from src.text_sentiment import predict_sentiment

    y_true = []
    y_pred = []

    print("\nRunning predictions on test set...\n")
    print(f"{'Text':<45} {'True':<10} {'Pred':<10}")
    print("-" * 65)

    for text, true_label in TEST_SAMPLES:
        result = predict_sentiment(text)
        pred_label = result["label"].lower()

        y_true.append(true_label)
        y_pred.append(pred_label)

        match = "✓" if true_label == pred_label else "✗"
        print(f"{text[:42]:<45} {true_label:<10} {pred_label:<10} {match}")

    # Calculate metrics
    print("\n" + "=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)

    # Accuracy
    acc = accuracy_score(y_true, y_pred)
    print(f"\nAccuracy: {acc:.1%}")

    # Classification Report (Precision, Recall, F1)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, digits=2))

    # Confusion Matrix
    labels = ["positive", "neutral", "negative"]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print("Confusion Matrix:")
    print(f"              Predicted")
    print(f"              {'Pos':>6} {'Neu':>6} {'Neg':>6}")
    print(f"Actual Pos    {cm[0][0]:>6} {cm[0][1]:>6} {cm[0][2]:>6}")
    print(f"       Neu    {cm[1][0]:>6} {cm[1][1]:>6} {cm[1][2]:>6}")
    print(f"       Neg    {cm[2][0]:>6} {cm[2][1]:>6} {cm[2][2]:>6}")

    print("\n" + "=" * 60)
    print("KEY METRICS EXPLAINED:")
    print("=" * 60)
    print("• Accuracy  = Overall % correct")
    print("• Precision = Of predicted X, how many were actually X")
    print("• Recall    = Of actual X, how many did we predict as X")
    print("• F1-Score  = Balance of precision & recall (main metric)")
    print("• Macro avg = Average across all classes (treats equally)")
    print("=" * 60)

if __name__ == "__main__":
    main()
