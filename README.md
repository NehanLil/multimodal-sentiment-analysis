# Multimodal Social Media Sentiment Analysis

A lightweight multimodal NLP system that analyzes sentiment and emotions from noisy social media text, images, and audio. The project combines rule-based text normalization, pretrained transformer models, BLIP-based image captioning, HuBERT speech emotion recognition, and late multimodal fusion. Built as a university-level case study using pretrained models — **no training required**.

## Overview

This repository contains:

- a Streamlit web application for interactive sentiment analysis,
- reusable source modules for normalization, text sentiment, emotion detection, image sentiment, audio sentiment, and fusion,
- baseline model comparison (VADER, TextBlob vs RoBERTa),
- unit and pipeline tests used for validation,
- the final case-study report in markdown form: `CASE_STUDY_REPORT.md`.

The system is designed for social media inputs where text is informal, noisy, and often paired with images or voice notes. Instead of training a new model from scratch, the project focuses on a practical and explainable pipeline built on strong pretrained components.

---

## Highlights

- Rule-based normalization for emoji, slang, hashtags, repeated characters, mentions, URLs, and profanity.
- Transformer-based sentiment prediction using a Twitter-specialized RoBERTa model.
- Fine-grained emotion detection using a DistilRoBERTa-based classifier.
- Image understanding via BLIP captioning + text sentiment analysis.
- Speech emotion recognition using HuBERT (SUPERB benchmark model).
- Baseline model comparison: VADER (lexicon) vs TextBlob (pattern) vs RoBERTa (transformer).
- Trimodal late fusion of text, image, and audio with configurable weights.
- Streamlit interface for text-only and multimodal analysis.

---

## Validation Summary

The current repository-level validation includes:

- `50/50` normalizer unit tests passed,
- audio sentiment module tests (error handling, emotion mapping),
- baseline model tests (VADER, TextBlob edge cases),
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
| **Image Sentiment** | BLIP generates captions, then analyzed by text sentiment model |
| **Audio Sentiment** | Speech emotion recognition using HuBERT, mapped to sentiment |
| **Model Comparison** | Side-by-side comparison of VADER, TextBlob, and RoBERTa |
| **Multimodal Fusion** | Weighted average combination of text + image + audio predictions |
| **Web Interface** | Interactive Streamlit demo with confidence bars and detailed breakdowns |

---

## Architecture

```
                    ┌─────────────────────────────────────┐
                    │            User Input               │
                    │   (Text + Image + Audio)            │
                    └───────────────┬─────────────────────┘
                                    │
          ┌─────────────────────────┼─────────────────────────┐
          │                         │                         │
          ▼                         ▼                         ▼
┌──────────────────┐      ┌──────────────────┐      ┌──────────────────┐
│ Text Normalizer  │      │   BLIP Model     │      │  HuBERT Model    │
│  (Rule-based)    │      │  (Captioning)    │      │ (Speech Emotion) │
│                  │      │                  │      │                  │
│ • Emoji → text   │      │ Image → Caption  │      │ Audio → Emotion  │
│ • Slang expand   │      │ "a family at     │      │ (angry/happy/    │
│ • Repeated chars │      │  the beach"      │      │  sad/neutral)    │
│ • Hashtag split  │      └────────┬─────────┘      └────────┬─────────┘
└────────┬─────────┘               │                         │
         │                         ▼                         │
         ▼               ┌──────────────────┐                │
┌──────────────────┐     │  Text Sentiment  │                │
│ Text Sentiment   │     │  (on caption)    │                │
│ (RoBERTa)        │     └────────┬─────────┘                │
│ + Emotion Model  │              │                          │
│ (DistilRoBERTa)  │              │                          │
└────────┬─────────┘              │                          │
         │                        │                          │
         └────────────────────────┼──────────────────────────┘
                                  │
                                  ▼
                       ┌──────────────────┐
                       │  Fusion Module   │
                       │ (Weighted Avg)   │
                       │ T=0.5 I=0.2 A=0.3│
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
├── app.py                       # Streamlit web interface
├── CASE_STUDY_REPORT.md         # Final case-study report (markdown)
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── src/
│   ├── __init__.py
│   ├── normalizer.py            # Rule-based text normalization
│   ├── text_sentiment.py        # RoBERTa sentiment model
│   ├── emotion_detection.py     # DistilRoBERTa emotion model
│   ├── image_sentiment.py       # BLIP captioning + sentiment
│   ├── audio_sentiment.py       # HuBERT speech emotion recognition
│   ├── baseline_models.py       # VADER and TextBlob baselines
│   └── fusion.py                # Multimodal fusion logic
├── data/
│   └── slang_dict.json          # Slang/abbreviation dictionary
├── test_pipeline.py             # End-to-end pipeline validation
├── test_profanity.py            # Context-aware profanity checks
├── test_holey.py                # Specific edge-case validation
├── generate_test_audio.py       # TTS-based test audio generator
└── tests/
    ├── test_normalizer.py       # Unit tests for text normalization
    ├── test_audio_sentiment.py  # Unit tests for audio module
    └── test_baseline_models.py  # Unit tests for VADER/TextBlob
```

---

## Models Used

| Model | Task | Source |
|---|---|---|
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Sentiment (Pos/Neg/Neu) | Trained on 124M tweets, fine-tuned on TweetEval |
| `j-hartmann/emotion-english-distilroberta-base` | Emotions (7 classes) | Fine-tuned on 6 diverse datasets |
| `Salesforce/blip-image-captioning-base` | Image captioning | Vision-language model for image descriptions |
| `superb/hubert-base-superb-er` | Speech emotion | HuBERT trained on IEMOCAP (4 emotions) |
| VADER | Baseline sentiment | Lexicon-based, optimized for social media |
| TextBlob | Baseline sentiment | Pattern-based sentiment analysis |

All models are downloaded automatically from HuggingFace on first run.

---

## Setup & Installation

### Prerequisites
- Python 3.9 or higher
- 6GB+ RAM recommended (multiple models loaded)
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

Run all tests:

```bash
pytest tests/ -v
```

Run the normalizer unit tests only:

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
3. **Optionally upload audio** (WAV, MP3, or OGG)
4. Click **Analyze**
5. View results:
   - **Normalized text** (cleaned version of input)
   - **Model comparison** (VADER vs TextBlob vs RoBERTa)
   - **Sentiment** with confidence bars
   - **Emotions** with confidence bars
   - **Image caption** (what the model "sees")
   - **Audio emotion** (detected from speech)
   - **Fused results** (all modalities combined)

### Example Inputs

| Input | Expected Sentiment | Expected Emotion |
|---|---|---|
| `OMG this is sooo funny lol` | Positive | Joy |
| `smh cant believe this...` | Negative | Anger/Disgust |
| `Just had lunch. It was okay.` | Neutral | Neutral |
| `I'm so scared what's happening?!` | Negative | Fear |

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

### Image Understanding (BLIP)
- BLIP generates a natural language caption for the image
- The caption is then analyzed by our text sentiment model
- More accurate than zero-shot prompting because each model does what it's best at
- Interpretable: users see the generated caption

### Speech Emotion (HuBERT)
- HuBERT analyzes acoustic features of speech (tone, pitch, intensity)
- Trained on IEMOCAP dataset with 4 emotions (angry, happy, sad, neutral)
- Emotions are mapped to sentiment (happy→positive, sad/angry→negative)

### Model Comparison
- **VADER**: Lexicon-based, fast, good for social media (handles emojis, slang)
- **TextBlob**: Pattern-based, simple, general-purpose
- **RoBERTa**: Transformer, best context understanding, slower

### Late Fusion
- "Late" because we combine predictions **after** each model has made its own decision
- We use a **weighted average** (text=50%, audio=30%, image=20% for trimodal)
- Text gets more weight because the text model is specifically trained for sentiment

---

## Limitations

- Only supports **English** text
- Audio model limited to 4 emotions (expanded via mapping)
- Slang dictionary covers ~100 common terms (may miss newer slang)
- Text model has a 512-token input limit
- Repository evaluations are case-study checks, not full benchmark experiments

---

## References

- Camacho-Collados et al. (2022). *TweetNLP: Cutting-Edge NLP for Social Media.* EMNLP.
- Loureiro et al. (2022). *TimeLMs: Diachronic Language Models from Twitter.* ACL.
- Hartmann, J. (2022). *Emotion English DistilRoBERTa-base.* HuggingFace.
- Li et al. (2022). *BLIP: Bootstrapping Language-Image Pre-training.* ICML.
- Hsu et al. (2021). *HuBERT: Self-Supervised Speech Representation Learning.* IEEE/ACM TASLP.
- Hutto & Gilbert (2014). *VADER: A Parsimonious Rule-based Model for Sentiment Analysis.* ICWSM.

---

## License

This project is for educational purposes (university submission).

---

## Changelog

### v3.0.0 (2026-04-08) — Research-Grade Evaluation & Bug Fixes

**Major Additions:**

| Component | Change | Details |
|-----------|--------|---------|
| **TweetEval Benchmark** | New | Full evaluation on 12,284 samples. Achieves 72.2% accuracy (standard benchmark). |
| **Multimodal Ablation** | New | 13-configuration ablation study with unimodal baselines and fair comparisons. |
| **Confidence Filtering** | New | Entropy-based reliability detection filters unreliable modalities (TTS audio). |
| **Adaptive Fusion** | New | Confidence-weighted fusion with tunable base weights. Fixed > Adaptive finding. |
| **Bootstrap CIs** | New | Statistical infrastructure for confidence intervals and McNemar's test. |

**Key Empirical Findings:**

| Finding | Details |
|---------|---------|
| **TweetEval Results** | 72.2% accuracy without normalization, 71.6% with normalization |
| **Normalization Tradeoff** | +6.2pp on profanity-heavy text, -0.6pp on general tweets |
| **Unimodal Baselines** | Text: 97.7%, Audio: 65.1%, Image: 53.5% (text dominates) |
| **Fixed > Adaptive** | With fair 0.7/0.3 weights, fixed fusion beats adaptive by 2.4pp |
| **Audio Reliability** | TTS audio: 0.58-0.75 reliability, Real audio: 0.94-1.00 reliability |

**Bug Fixes:**

| Bug | Fix |
|-----|-----|
| **BLIP Hallucination** | Removed "people in this photo are" prompt that caused hallucinations |
| **fusion.py Copy-Paste** | Fixed `raw_weights["audio"]` storing wrong value (was `audio_conf`, now `audio_effective`) |
| **Slang Punctuation Loss** | Fixed "lol!" becoming "laughing out loud" (now preserves "!") |

**Improvements:**

| Improvement | Details |
|-------------|---------|
| **Caption Enhancement** | Added ~40 sentiment keywords for better caption-to-sentiment mapping |
| **Real Audio Samples** | Integrated real human audio from `test_media/audio/natural/` |
| **Fair Ablation** | All comparisons now use explicit weights for reproducibility |
| **Unimodal Support** | Ablation now includes Image-Only and Audio-Only baselines |

**Files Added:**
- `evaluation/benchmark_loader.py` — TweetEval dataset loader
- `evaluation/multimodal_samples.py` — 43 curated multimodal samples
- `evaluation/multimodal_ablation.py` — Full ablation study runner
- `evaluation/eval_benchmark.py` — Core evaluation with bootstrap CIs
- `evaluation/run_publication_eval.py` — Publication evaluation suite
- `tests/test_fusion.py` — 36 fusion module tests
- `AI_CONTEXT.md` — Comprehensive AI agent context document

**Files Modified:**
- `src/fusion.py` — Added adaptive fusion, confidence computation, bug fix
- `src/image_sentiment.py` — BLIP prompt fix, caption enhancement, confidence output
- `src/audio_sentiment.py` — Added reliability detection, entropy-based scoring
- `src/normalizer.py` — Fixed slang punctuation preservation

**Honest Claims (Paper-Ready):**
- System achieves 72.2% on TweetEval (standard benchmark)
- Text is dominant modality; image/audio provide marginal value
- Confidence filtering prevents unreliable modalities from degrading performance
- Context-aware normalization helps profanity (+6.2pp) but slightly hurts general text (-0.6pp)
- Fixed-weight fusion provides implicit regularization against overconfident weak modalities

---

### v2.0.0 (2024-03)

**Major Changes:**

| Component | Change | Details |
|-----------|--------|---------|
| **Image Analysis** | CLIP → BLIP | Replaced zero-shot CLIP prompting with BLIP image captioning. Captions are analyzed by text sentiment model for better accuracy and interpretability. |
| **Audio Support** | New | Added speech emotion recognition using HuBERT (superb/hubert-base-superb-er). Supports WAV/MP3/OGG uploads. |
| **Baseline Models** | New | Added VADER and TextBlob for model comparison. Shows side-by-side results vs RoBERTa. |
| **Trimodal Fusion** | New | Extended fusion to support text + image + audio with configurable weights. |

**Improvements:**

| Improvement | Details |
|-------------|---------|
| **Lazy Loading** | All models now load on-demand (faster app startup) |
| **Error Handling** | Audio processing includes validation for empty/invalid/short files |
| **Caption Display** | Image analysis shows generated caption ("what the model sees") |
| **Test Coverage** | Added unit tests for audio_sentiment.py and baseline_models.py |

**Files Added:**
- `src/audio_sentiment.py` — HuBERT speech emotion recognition
- `src/baseline_models.py` — VADER and TextBlob implementations
- `tests/test_audio_sentiment.py` — Audio module tests
- `tests/test_baseline_models.py` — Baseline model tests
- `generate_test_audio.py` — TTS-based test audio generator

**Files Modified:**
- `src/image_sentiment.py` — Rewritten for BLIP captioning
- `src/fusion.py` — Added trimodal fusion functions
- `src/text_sentiment.py` — Converted to lazy loading
- `src/emotion_detection.py` — Converted to lazy loading
- `app.py` — Updated UI for audio, baselines, captions

---

### v1.0.0 (Initial Release)

**Features:**
- Text normalization (emoji, slang, hashtags, URLs, mentions)
- RoBERTa sentiment analysis
- DistilRoBERTa emotion detection
- CLIP zero-shot image sentiment
- Bimodal fusion (text + image)
- Streamlit web interface
- 50 normalizer unit tests
- Case study report

**Models:**
- `cardiffnlp/twitter-roberta-base-sentiment-latest`
- `j-hartmann/emotion-english-distilroberta-base`
- `openai/clip-vit-base-patch32`
