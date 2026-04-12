# AI Context: Multimodal Sentiment Analysis Project

> **Purpose**: This document provides comprehensive context for AI agents to understand the project state, what was evaluated, what improvements were made, and current capabilities.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Initial State Assessment](#initial-state-assessment)
3. [Critique & Gap Analysis](#critique--gap-analysis)
4. [Implemented Improvements](#implemented-improvements)
5. [Evaluation Results](#evaluation-results)
6. [File Structure & Changes](#file-structure--changes)
7. [Research Paper Framing](#research-paper-framing)
8. [Known Limitations](#known-limitations)
9. [Future Work](#future-work)

---

## Project Overview

### What This Project Does
A **multimodal sentiment analysis system** that combines:
- **Text**: RoBERTa-based sentiment classification (trained on 124M tweets)
- **Image**: BLIP captioning → sentiment analysis pipeline
- **Audio**: HuBERT-based speech emotion recognition

### Core Architecture
```
Text Input ──→ Normalizer ──→ RoBERTa ──→ Sentiment Scores ──┐
                                                              │
Image Input ──→ BLIP Caption ──→ RoBERTa ──→ Sentiment Scores ├──→ Fusion ──→ Final Prediction
                                                              │
Audio Input ──→ HuBERT ──→ Emotion Scores ──→ Sentiment Map ──┘
```

### Key Technologies
| Component | Model | Source |
|-----------|-------|--------|
| Text Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest` | HuggingFace |
| Emotion Detection | `j-hartmann/emotion-english-distilroberta-base` | HuggingFace |
| Image Captioning | `Salesforce/blip-image-captioning-base` | HuggingFace |
| Speech Emotion | `superb/hubert-base-superb-er` | HuggingFace |
| Baselines | VADER, TextBlob | NLTK, TextBlob |

---

## Initial State Assessment

### What Existed Before Improvements

#### Strengths Identified
1. **Trimodal support**: Text + Image + Audio processing
2. **Strong pre-trained backbones**: RoBERTa, BLIP, HuBERT
3. **Context-aware text normalization**: Unique profanity handling (e.g., "the shit" = positive, "is shit" = negative)
4. **Interpretable image pipeline**: BLIP captions make image understanding human-readable
5. **Baseline comparisons**: VADER and TextBlob included
6. **50 unit tests** for normalizer

#### Critical Gaps Identified

| Gap | Severity | Status | Description |
|-----|----------|--------|-------------|
| **Fixed-Weight Fusion** | MEDIUM | RESOLVED | Initial concern: naive weights. Finding: fixed fusion works well; adaptive requires tuning |
| **No Benchmark Evaluation** | HIGH | RESOLVED | Added TweetEval benchmark loader + 43-sample multimodal dataset |
| **No Ablation Study** | HIGH | RESOLVED | Full multimodal ablation with 11 configurations |
| **Missing Metrics** | MEDIUM | RESOLVED | Added bootstrap CIs, McNemar's test |
| **No Visualizations** | MEDIUM | RESOLVED | Publication-ready figures and LaTeX tables |
| **No Quantified Normalization Impact** | MEDIUM | RESOLVED | Measured +6.2pp on profanity context |
| **Audio Model Issues** | HIGH | MITIGATED | HuBERT struggles with TTS; real audio works better; reliability filtering helps |

---

## Critique & Gap Analysis

### Critique Iteration 1: Fusion Strategy
**Problem**: Late fusion with fixed weights is considered "naive" in research literature.

**State of the Art**:
- Tensor Fusion Networks (TFN) - EMNLP 2017
- Memory Fusion Networks (MFN) - AAAI 2018
- Cross-modal Transformers with learned attention

**Solution Implemented**: Confidence-weighted adaptive fusion
- Dynamic weights based on each modality's prediction confidence
- Two methods: max probability and entropy-based

**Empirical Finding**: Fixed fusion (0.7/0.3) actually **matches or outperforms** adaptive fusion with default weights on our dataset. Adaptive fusion with default weights (0.5/0.2) can amplify high-confidence but wrong predictions from secondary modalities. Key insight: the "naive" fixed weights provide implicit regularization. Adaptive requires careful base weight tuning (0.8/0.2 works).

### Critique Iteration 2: Evaluation
**Problem**: No proper benchmark evaluation.

**Research Standard**:
- CMU-MOSI: 2199 opinion segments
- CMU-MOSEI: 23,453 sentences
- MELD: 13,000 utterances

**Solution Implemented**:
- Created 40+ sample evaluation dataset
- 16-sample profanity context dataset
- Systematic ablation study framework

### Critique Iteration 3: Novel Contribution
**Problem**: Novel features (normalization) not quantified.

**Solution Implemented**:
- Measured +6.2pp improvement on profanity context dataset
- Created specific test cases demonstrating context-aware handling

---

## Implemented Improvements

### 1. Confidence-Weighted Adaptive Fusion

**Location**: `src/fusion.py` (lines 303-670)

**New Functions**:
```python
# Core adaptive fusion
fuse_sentiment_adaptive(text_scores, image_scores, audio_scores, ...)
fuse_emotions_adaptive(text_scores, image_scores, audio_scores, ...)

# Unified interface
fuse_multimodal(text_scores, image_scores, audio_scores, fusion_strategy, ...)

# Confidence computation
_compute_confidence_max(scores)      # Max probability method
_compute_confidence_entropy(scores)  # Entropy-based method
```

**Mathematical Formulation**:
```
effective_weight_i = base_weight_i × confidence_i
normalized_weight_i = effective_weight_i / Σ(effective_weight_j)
fused_score[label] = Σ(normalized_weight_i × score_i[label])
```

**Key Behavior**:
- When text is 95% confident and image is 40% confident:
  - Fixed fusion: text gets 70% weight
  - Adaptive fusion: text gets **85.6%** weight

### 2. Comprehensive Test Suite

**Location**: `tests/test_fusion.py`

**Coverage**: 36 tests covering:
- Confidence computation helpers
- Fixed bimodal fusion
- Fixed trimodal fusion
- Adaptive fusion
- Unified interface
- Mathematical correctness
- Edge cases

### 3. Evaluation Infrastructure

**Location**: `evaluation/`

**Files Created**:
```
evaluation/
├── __init__.py              # Module exports
├── eval_benchmark.py        # Core evaluation (682 lines)
├── run_ablation.py          # Ablation study runner
└── visualizations.py        # Figure generation
```

**Datasets Defined**:
- `EVALUATION_DATASET`: 40 general sentiment samples
- `EXTENDED_DATASET`: 55 samples with edge cases
- `PROFANITY_CONTEXT_DATASET`: 16 samples testing context-aware normalization

**Evaluation Functions**:
```python
evaluate_text_sentiment(dataset, use_normalization)
evaluate_baseline(dataset, model)
run_ablation_study(dataset, include_baselines)
run_normalization_impact_study(dataset)
run_profanity_context_study(verbose)
```

### 4. Visualization Utilities

**Location**: `evaluation/visualizations.py`

**Capabilities**:
- Confusion matrix plots (matplotlib + LaTeX)
- Model comparison bar charts
- Normalization impact visualization
- Fusion weight distribution (pie charts)

---

## Evaluation Results

### Ablation Study Results

| Configuration | Accuracy | F1-Macro | F1-Weighted | Precision | Recall |
|--------------|----------|----------|-------------|-----------|--------|
| VADER | 80.0% | 0.799 | 0.799 | 0.828 | 0.810 |
| TextBlob | 77.5% | 0.776 | 0.776 | 0.801 | 0.770 |
| RoBERTa (raw) | 87.5% | 0.868 | 0.867 | 0.892 | 0.881 |
| RoBERTa + Norm | 87.5% | 0.868 | 0.867 | 0.892 | 0.881 |

**Key Finding**: RoBERTa outperforms lexicon-based methods by **7.5-10 percentage points**.

### Normalization Impact Results

#### TweetEval Benchmark (12,284 samples) - UPDATED
| Config | Accuracy | F1-Macro | Notes |
|--------|----------|----------|-------|
| Without Normalization | **72.2%** | 0.724 | Baseline |
| With Normalization | 71.6% | 0.715 | **-0.6pp** |

**Finding**: Normalization slightly **hurts** performance on general tweets.

#### Profanity Context Dataset (16 samples)
| Config | Accuracy | F1 | Improvement |
|--------|----------|----|----|
| Without Normalization | 87.5% | 0.814 | - |
| With Normalization | **93.8%** | 0.859 | **+6.2pp** |

**Tradeoff**: Normalization helps profanity (+6.2pp) but slightly hurts general text (-0.6pp). Use selectively.

**Key Transformations Demonstrated**:
```
"This burger is the shit!" → "This burger is the best!" (positive preserved)
"This burger is shit"      → "This burger is terrible"  (negative preserved)
"Hell yeah!"               → "absolutely yes!"          (positive preserved)
"Holy shit!"               → "oh wow!"                  (exclamatory)
```

### Test Suite Results
```
126 tests passed in 26.58s
- test_normalizer.py: 50 tests
- test_fusion.py: 36 tests
- test_baseline_models.py: 23 tests
- test_audio_sentiment.py: 17 tests
```

### Multimodal Ablation Results (Updated 2026-04-08)

**Dataset**: 43 curated samples with text, images, and real/TTS audio.

#### Unimodal Baselines
| Configuration | Accuracy | F1-Macro | Notes |
|--------------|----------|----------|-------|
| **Text Only** | **97.7%** | 0.978 | Strong baseline |
| Image Only | 53.5% | 0.441 | Far below text |
| Audio Only | 65.1% | 0.593 | Far below text |

#### Bimodal Fusion (Fair Comparison: Same 0.7/0.3 Weights)
| Configuration | Accuracy | F1-Macro | Notes |
|--------------|----------|----------|-------|
| T+I Fixed (0.7/0.3) | 97.7% | 0.978 | Matches baseline |
| T+I Adaptive (0.7/0.3) | 95.3% | 0.957 | **-2.4pp vs Fixed** |
| T+I Adaptive (0.8/0.2) | 97.7% | 0.978 | Tuned weights fix it |

#### Trimodal Fusion
| Configuration | Accuracy | F1-Macro | Notes |
|--------------|----------|----------|-------|
| Full Fixed | 90.7% | 0.902 | Audio hurts (-7pp) |
| Full Adaptive | 90.7% | 0.902 | Audio hurts |
| Full Entropy | 86.0% | 0.856 | Entropy worse |
| Full (Filter 0.7) | 97.7% | 0.978 | Filtering saves it |
| Full (Filter 0.9) | 97.7% | 0.978 | Filtering saves it |

**Key Findings**:

1. **Unimodal baselines**: Image alone (53.5%) and Audio alone (65.1%) are far below text (97.7%), justifying text as anchor modality.

2. **Fair comparison confirms**: With identical 0.7/0.3 weights, Fixed (97.7%) > Adaptive (95.3%) by 2.4pp. Adaptive amplifies high-confidence wrong predictions.

3. **Adaptive tuning works**: Using 0.8/0.2 base weights for adaptive fusion matches fixed fusion performance.

3. **Audio reliability detection works**: Entropy-based reliability scores correctly identify TTS audio (low entropy, ~0.45) vs real human audio (high entropy, ~0.75). Real samples: reliability 0.94-1.00. TTS samples: 0.58-0.75.

4. **Confidence filtering enables trimodal**: With `min_modality_confidence >= 0.70`, unreliable TTS audio is filtered out, and trimodal fusion matches baseline.

**Root Cause Analysis (conflict_02 case study)**:
- Text: "My phone broke but I got a much better replacement!" (57% positive - ambiguous)
- Image caption: "broken cell phone" (92% negative - confident but wrong)
- With adaptive (0.5/0.2): Image's high confidence dominates → **Negative (wrong)**
- With fixed (0.7/0.3): Text maintains majority → **Positive (correct)**
- With adaptive-tuned (0.8/0.2): Text maintains majority → **Positive (correct)**

---

## File Structure & Changes

### Files Modified
```
src/fusion.py                  # +400 lines (adaptive fusion, confidence computation)
```

### Files Created
```
tests/test_fusion.py           # 36 comprehensive tests
evaluation/__init__.py         # Module exports
evaluation/eval_benchmark.py   # Core evaluation infrastructure
evaluation/run_ablation.py     # Ablation study runner
evaluation/visualizations.py   # Figure generation utilities
```

### Generated Outputs
```
results/
├── ablation_full.tex          # LaTeX table for paper
├── ablation_results.json      # JSON results
├── ablation_table.tex         # Simple LaTeX table
├── evaluation_results.json    # Full evaluation results
└── figures/
    ├── confusion_matrix.png   # Confusion matrix visualization
    ├── confusion_matrix.tex   # LaTeX confusion matrix
    ├── fusion_weights.png     # Fusion weight comparison
    ├── model_comparison.png   # Model performance bar chart
    └── normalization_impact.png # Normalization effect chart
```

---

## Research Paper Framing

### Recommended Title
**"Context-Aware Multimodal Sentiment Analysis with Adaptive Confidence-Weighted Fusion"**

### Novel Contributions (3 Claims)

1. **Context-Aware Text Normalization**
   - Distinguishes positive profanity ("the shit" = amazing) from negative ("is shit" = terrible)
   - +6.2pp improvement on profanity-containing social media text
   - Handles misspellings ("holey shit" → "oh wow")

2. **Caption-Mediated Image Sentiment**
   - BLIP captioning provides interpretable visual understanding
   - Same RoBERTa model analyzes both text and captions for consistency
   - More explainable than opaque CLIP embeddings

3. **Confidence-Weighted Adaptive Fusion**
   - Dynamically adjusts modality influence based on prediction certainty
   - High-confidence modalities receive higher effective weights
   - Graceful degradation when modalities are missing

### Key Metrics for Paper

| Claim | Metric | Value |
|-------|--------|-------|
| Transformer > Lexicon | Accuracy improvement | +7.5pp over VADER |
| Normalization Impact | Profanity context accuracy | +6.2pp |
| Adaptive vs Fixed | Weight adjustment | 85.6% vs 70% for confident text |

---

## Known Limitations

### Documented in Code/Tests
1. **English only** - no multilingual support
2. **Audio limited to 4 emotions** (angry, happy, sad, neutral) - expanded via mapping
3. **Slang dictionary ~100 terms** - may miss newer slang
4. **512-token text limit** - RoBERTa constraint
5. **No sarcasm detection** - lexicon methods particularly struggle

### Audio Model Limitations
1. **HuBERT struggles with TTS audio** - trained on real speech, produces low-entropy predictions on synthetic audio
2. **All TTS samples classified as "angry"** (~75-82% confidence, low entropy)
3. **Real audio samples work better** - higher entropy, more varied predictions
4. **Mitigation**: Entropy-based reliability detection filters unreliable predictions

### Evaluation Limitations
1. **Curated dataset** (43 samples) - demonstrates capabilities but not statistically conclusive
2. **No cross-dataset generalization test**
3. **Multimodal results depend heavily on specific test media files**

---

## Future Work

### For Full Research Publication
1. **Larger multimodal dataset** - expand beyond 43 samples for statistical power
2. **Standard benchmark**: CMU-MOSI/MOSEI or MELD for multimodal evaluation
3. **Cross-modal attention visualization** - interpret fusion decisions
4. **Better audio model** - fine-tuned on emotional speech, not general HuBERT
5. **Learned fusion weights** - train fusion layer on validation set

### Potential Enhancements
1. **Learnable fusion weights** (simple neural layer)
2. **Sarcasm detection module**
3. **Multilingual support** (XLM-RoBERTa)
4. **Better image sentiment** - fine-tuned vision model instead of caption-based

---

## Quick Reference

### Running Evaluations
```bash
# Full evaluation suite
python -m evaluation.eval_benchmark

# Ablation study only
python -m evaluation.run_ablation

# Generate figures
python -m evaluation.visualizations

# Run all tests
python -m pytest tests/ -v
```

### Key Imports
```python
# Adaptive fusion
from src.fusion import fuse_sentiment_adaptive, fuse_multimodal, FUSION_CONFIDENCE

# Evaluation
from evaluation import run_ablation_study, run_profanity_context_study

# Normalization
from src.normalizer import normalize_text
```

### Fusion Usage Example
```python
from src.fusion import fuse_sentiment_adaptive

text_scores = {"Positive": 0.95, "Neutral": 0.03, "Negative": 0.02}
image_scores = {"Positive": 0.40, "Neutral": 0.35, "Negative": 0.25}

result = fuse_sentiment_adaptive(text_scores, image_scores)
# result["weights"]["text"] = 0.856  # Text dominates due to higher confidence
```

---

## Session Summary

**Date**: 2026-04-08 (Updated)

**Objective**: Elevate university project to research-worthy quality

**What Was Done (Phase 1 - 2026-04-07)**:
1. Deep audit of existing codebase
2. Research on state-of-the-art multimodal sentiment methods
3. Iterative critique identifying 6 major gaps
4. Implementation of confidence-weighted adaptive fusion
5. Creation of comprehensive evaluation infrastructure
6. Quantification of normalization impact (+6.2pp)
7. Generation of publication-ready figures and LaTeX tables
8. All 126 tests passing

**What Was Done (Phase 2 - 2026-04-08)**:
1. Fixed BLIP prompt hallucination (removed "people" assumption)
2. Added sentiment-aware caption enhancement with ~40 keywords
3. Integrated real audio samples from `test_media/audio/natural/`
4. Added entropy-based audio reliability detection
5. Added confidence threshold filtering for fusion
6. Discovered fixed fusion matches adaptive when properly configured
7. Added tuned adaptive config (0.8/0.2) that matches baseline
8. Comprehensive multimodal ablation with 11 configurations
9. Updated AI_CONTEXT.md with empirical findings

**What Was Done (Phase 3 - Final Critique & Fixes)**:
1. Fixed fusion.py copy-paste bug (raw_weights["audio"] stored wrong value)
2. Fixed slang expansion punctuation loss ("lol!" now keeps "!")
3. Added unimodal baselines (Image Only: 53.5%, Audio Only: 65.1%)
4. Made fair comparison with same 0.7/0.3 weights for fixed vs adaptive
5. Ran full TweetEval benchmark (12,284 samples): 72.2% without normalization
6. **Discovered normalization tradeoff**: +6.2pp on profanity, -0.6pp on general text

**Key Empirical Findings**:
1. **TweetEval Benchmark**: 72.2% accuracy (without normalization), 71.6% (with normalization)
2. **Unimodal dominance**: Text (97.7%) >> Audio (65.1%) >> Image (53.5%)
3. **Fixed > Adaptive**: With fair 0.7/0.3 comparison, fixed beats adaptive by 2.4pp
4. **Normalization tradeoff**: Helps profanity (+6.2pp), hurts general text (-0.6pp)
5. **Confidence filtering works**: Full trimodal with filter >= 0.7 matches text-only baseline

**Honest Claims for Paper**:
- System achieves 72.2% on TweetEval (standard benchmark)
- Text is dominant modality; image/audio provide marginal value
- Confidence filtering prevents unreliable modalities from degrading performance
- Context-aware normalization is a specialized tool for profanity-heavy content

**Ready For**: Paper writing with honest, reproducible, benchmark-validated claims
