# Multimodal Social Media Text Normalization and Sentiment Analysis

A lightweight multimodal NLP system that analyzes sentiment and emotions from noisy social media text and optional images. The project combines rule-based text normalization, pretrained transformer models, CLIP-based image understanding, and late multimodal fusion. Built as a university-level case study using pretrained models — **no training required**.

## Overview

This repository contains:

- a Streamlit web application for interactive sentiment analysis,
- reusable source modules for normalization, text sentiment, emotion detection, image sentiment, and fusion,
- unit and pipeline tests used for validation,
- the final case-study report in markdown form: `CASE_STUDY_REPORT.md`.

The system is designed for social media inputs where text is informal, noisy, and often paired with images. Instead of training a new model from scratch, the project focuses on a practical and explainable pipeline built on strong pretrained components.

---

## Highlights

- Rule-based normalization for emoji, slang, hashtags, repeated characters, mentions, URLs, and profanity.
- Transformer-based sentiment prediction using a Twitter-specialized RoBERTa model.
- Fine-grained emotion detection using a DistilRoBERTa-based classifier.
- Zero-shot image sentiment and emotion estimation using OpenAI CLIP.
- Late fusion of text and image evidence with configurable weights.
- Streamlit interface for text-only and multimodal analysis.

---

## Validation Summary

The current repository-level validation includes:

- `50/50` normalizer unit tests passed,
- successful text-only and multimodal pipeline checks,
- curated sentiment and emotion sanity sets used in the case-study report,
- a small local image evaluation used to analyze the behavior of the image branch.

These results are discussed in detail in `CASE_STUDY_REPORT.md`.

---

## Features

| Feature | Description |
|---|---|
| **Text Normalization** | Rule-based cleaning of social media text: emoji→text, slang expansion, repeated char reduction, hashtag segmentation |
| **Sentiment Analysis** | 3-class prediction (Positive / Neutral / Negative) using RoBERTa trained on 124M tweets |
| **Emotion Detection** | 7-class prediction (anger, disgust, fear, joy, neutral, sadness, surprise) using DistilRoBERTa |
| **Image Sentiment** | Zero-shot image sentiment analysis using OpenAI CLIP |
| **Multimodal Fusion** | Weighted average combination of text + image predictions |
| **Web Interface** | Interactive Streamlit demo with confidence bars and side-by-side comparisons |

---

## Architecture

```
                    ┌─────────────────┐
                    │   User Input    │
                    │  (Text + Image) │
                    └───────┬─────────┘
                            │
              ┌─────────────┴──────────────┐
              │                            │
              ▼                            ▼
    ┌──────────────────┐        ┌──────────────────┐
    │ Text Normalizer  │        │   CLIP Model     │
    │  (Rule-based)    │        │ (Zero-shot)      │
    │                  │        │                  │
    │ • Emoji → text   │        │ Image → Sentiment│
    │ • Slang expand   │        │ Image → Emotions │
    │ • Repeated chars │        │                  │
    │ • Hashtag split  │        └────────┬─────────┘
    └────────┬─────────┘                 │
             │                           │
             ▼                           │
    ┌──────────────────┐                 │
    │ Text Sentiment   │                 │
    │ (RoBERTa)        │                 │
    │ + Emotion Model  │                 │
    │ (DistilRoBERTa)  │                 │
    └────────┬─────────┘                 │
             │                           │
             └───────────┬───────────────┘
                         │
                         ▼
              ┌──────────────────┐
              │  Fusion Module   │
              │ (Weighted Avg)   │
              │ Text=0.7 Img=0.3 │
              └────────┬─────────┘
                       │
                       ▼
              ┌──────────────────┐
              │  Final Output    │
              │ • Sentiment      │
              │ • Emotions       │
              │ • Confidence     │
              └──────────────────┘
```

---

## Project Structure

```
multimodal_sentiment/
├── app.py                      # Streamlit web interface
├── CASE_STUDY_REPORT.md        # Final case-study report (markdown)
├── requirements.txt            # Python dependencies
├── README.md                   # This file
├── src/
│   ├── __init__.py
│   ├── normalizer.py           # Rule-based text normalization
│   ├── text_sentiment.py       # RoBERTa sentiment model
│   ├── emotion_detection.py    # DistilRoBERTa emotion model
│   ├── image_sentiment.py      # CLIP zero-shot image analysis
│   └── fusion.py               # Multimodal fusion logic
├── data/
│   └── slang_dict.json         # Slang/abbreviation dictionary
├── test_pipeline.py            # End-to-end pipeline validation
├── test_profanity.py           # Context-aware profanity checks
├── test_holey.py               # Specific edge-case validation
└── tests/
    └── test_normalizer.py      # Unit tests for text normalization
```

---

## Models Used

| Model | Task | Source |
|---|---|---|
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Sentiment (Pos/Neg/Neu) | Trained on 124M tweets, fine-tuned on TweetEval |
| `j-hartmann/emotion-english-distilroberta-base` | Emotions (7 classes) | Fine-tuned on 6 diverse datasets |
| `openai/clip-vit-base-patch32` | Image understanding | Zero-shot image-text similarity |

All models are downloaded automatically from HuggingFace on first run.

---

## Setup & Installation

### Prerequisites
- Python 3.9 or higher
- 4GB+ RAM recommended (models are loaded into memory)
- Internet connection (for first-time model download)

### Steps

1. **Clone or download this project**
   ```bash
   cd multimodal_sentiment
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   venv\Scripts\activate        # Windows
   # source venv/bin/activate   # macOS/Linux
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the app**
   ```bash
   streamlit run app.py
   ```

5. **Open in browser** — Streamlit will show a URL (usually `http://localhost:8501`)

---

## Quick Validation

Run the normalizer unit tests:

```bash
pytest tests/test_normalizer.py -q
```

Run the full pipeline check:

```bash
python test_pipeline.py
```

---

## How to Use

1. **Enter text** in the text area (e.g., a tweet or social media post)
2. **Optionally upload an image** (JPG, PNG, or WebP)
3. Click **🚀 Analyze**
4. View results:
   - **Normalized text** (cleaned version of input)
   - **Sentiment** with confidence bars
   - **Emotions** with confidence bars
   - **Fused results** when an image is provided (text + image combined)

### Example Inputs

| Input | Expected Sentiment | Expected Emotion |
|---|---|---|
| `OMG 😂😂 this is sooo funny lol` | Positive | Joy |
| `smh cant believe this... 🙄🙄🙄` | Negative | Anger/Disgust |
| `Just had lunch. It was okay.` | Neutral | Neutral |
| `I'm so scared 😨😨 what's happening?!` | Negative | Fear |

---

## Key Concepts (for Viva)

### Text Normalization
- **Rule-based** approach: no ML model, just regex patterns and dictionaries
- Handles 5 types of noise: emojis, slang, repeated chars, hashtags, URLs/mentions
- Easy to explain and debug

### Sentiment vs Emotion
- **Sentiment**: Overall polarity (Positive / Neutral / Negative)
- **Emotions**: Specific feelings (joy, sadness, anger, fear, surprise, disgust, neutral)
- We use **two separate models** for these tasks

### Zero-Shot Classification (CLIP)
- CLIP was trained to understand the relationship between images and text descriptions
- We give it prompts like "a photo expressing happiness" and "a photo expressing sadness"
- It scores how well the image matches each description — **no training needed**

### Late Fusion
- "Late" because we combine predictions **after** each model has made its own decision
- We use a **weighted average** (text=70%, image=30%)
- Text gets more weight because the text model is specifically trained for sentiment

---

## Limitations

- Only supports **English** text
- Image analysis is approximate (CLIP is not specifically trained for sentiment)
- Slang dictionary covers ~100 common terms (may miss newer slang)
- Text model has a 512-token input limit
- Repository image evaluations are small case-study checks, not full benchmark experiments

---

## References

- Camacho-Collados et al. (2022). *TweetNLP: Cutting-Edge NLP for Social Media.* EMNLP.
- Loureiro et al. (2022). *TimeLMs: Diachronic Language Models from Twitter.* ACL.
- Hartmann, J. (2022). *Emotion English DistilRoBERTa-base.* HuggingFace.
- Radford et al. (2021). *Learning Transferable Visual Models from Natural Language Supervision.* ICML.

---

## License

This project is for educational purposes (university submission).
