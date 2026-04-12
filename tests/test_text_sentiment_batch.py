"""
Unit tests for batched text sentiment inference.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import src.text_sentiment as text_sentiment


class _FakeConfig:
    id2label = {
        0: "negative",
        1: "neutral",
        2: "positive",
    }


class _FakeTokenizer:
    def __call__(self, texts, return_tensors="pt", truncation=True, padding=False, max_length=512):
        if isinstance(texts, str):
            texts = [texts]

        codes = []
        for text in texts:
            lower = text.lower()
            if "love" in lower:
                codes.append(2)
            elif "hate" in lower:
                codes.append(-2)
            else:
                codes.append(0)

        tensor = torch.tensor(codes, dtype=torch.float32).unsqueeze(1)
        return {"input_ids": tensor}


class _FakeOutput:
    def __init__(self, logits):
        self.logits = logits


class _FakeModel:
    def eval(self):
        return self

    def __call__(self, **encoded):
        inputs = encoded["input_ids"].squeeze(1).tolist()
        logits = []
        for code in inputs:
            if code > 0:
                logits.append([-1.0, 0.0, 3.0])
            elif code < 0:
                logits.append([3.0, 0.0, -1.0])
            else:
                logits.append([0.0, 3.0, 0.0])
        return _FakeOutput(torch.tensor(logits, dtype=torch.float32))


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(
        text_sentiment,
        "_load_model",
        lambda: (_FakeTokenizer(), _FakeConfig(), _FakeModel()),
    )


def test_single_prediction_shape():
    result = text_sentiment.predict_sentiment("I love this")
    assert result["label"] == "Positive"
    assert "scores" in result
    assert abs(sum(result["scores"].values()) - 1.0) < 0.01


def test_batch_predictions_match_expected_labels():
    results = text_sentiment.predict_sentiment_batch(
        ["I love this", "I hate this", "Just a statement"],
        batch_size=2,
    )
    assert [r["label"] for r in results] == ["Positive", "Negative", "Neutral"]


def test_empty_batch_returns_empty_list():
    assert text_sentiment.predict_sentiment_batch([]) == []
