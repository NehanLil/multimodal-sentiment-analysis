# Research Paper: Multimodal Sentiment Analysis

## Paper Details

**Title**: Context-Aware Multimodal Sentiment Analysis with Confidence-Filtered Late Fusion

**Authors**: Nehan Lil, Yuvraj Sharma, Kousthub Eswar Reddy

**Faculty Advisor**: Dr. Rajeshkannan R

**Format**: IEEE Conference (IEEEtran)

---

## Files

| File | Description |
|------|-------------|
| `multimodal_sentiment_paper.tex` | Main LaTeX source (563 lines) |
| `compile.bat` | Windows batch script to compile PDF |
| `generate_paper_figures.py` | Compatibility entry point for figure generation |
| `paper_figure_builder.py` | Maintained figure-generation script |
| `paper_metrics.json` | Versioned metric snapshot used by the paper package |
| `figures/` | Publication-quality figures (PNG + PDF) |

---

## Figures

| Figure | Description |
|--------|-------------|
| `fig1_tweeteval_benchmark` | Model comparison on TweetEval (n=12,284) |
| `fig2_unimodal_baselines` | Unimodal performance comparison |
| `fig3_fusion_comparison` | Fusion strategy ablation |
| `fig4_normalization_tradeoff` | Normalization impact trade-off |
| `fig5_audio_reliability` | Entropy-based reliability detection |
| `fig6_architecture` | System architecture diagram |
| `fig7_confusion_matrix` | RoBERTa confusion matrix on TweetEval |

---

## Paper Structure

1. **Abstract** - Summary of contributions and findings
2. **Introduction** - Problem motivation and contributions
3. **Related Work** - Text sentiment, multimodal fusion, vision-language, speech emotion
4. **Methodology** - Detailed system description
   - Context-aware normalization
   - Caption-mediated image analysis
   - Audio reliability detection
   - Confidence-filtered late fusion
5. **Experimental Setup** - Datasets, baselines, metrics
6. **Results** - Comprehensive evaluation
   - TweetEval benchmark (72.2%)
   - Normalization trade-off (+6.2pp / -0.6pp)
   - Unimodal baselines
   - Fusion comparison (Fixed > Adaptive by 2.4pp)
   - Audio reliability detection
7. **Discussion** - When multimodal helps, fusion insights, limitations
8. **Conclusion** - Summary and future work
9. **References** - 10 properly formatted citations

---

## Key Claims (Honest & Paper-Ready)

1. **TweetEval**: 72.2% accuracy on standard benchmark (12,284 samples)
2. **Text Dominates**: 97.7% vs Audio 65.1% vs Image 53.5%
3. **Fixed > Adaptive**: By 2.4pp with fair 0.7/0.3 comparison
4. **Normalization Trade-off**: +6.2pp on profanity, -0.6pp on general
5. **Confidence Filtering**: Prevents unreliable modalities from degrading performance

## Reproducibility Notes

- Figures are generated from `paper_metrics.json`, not from hardcoded numbers inside the plotting script.
- All four TweetEval models (VADER, TextBlob, RoBERTa raw, RoBERTa + Norm) were evaluated on the same 12,284-sample test split.
- The multimodal section should be treated as a curated case-study evaluation, not a large public benchmark.
- Audio reliability data covers 6 samples (4 TTS, 2 real human speech) from `results/audio_reliability.json`.

---

## Compilation

### Option 1: Windows
```batch
compile.bat
```

### Option 2: Linux/Mac
```bash
pdflatex multimodal_sentiment_paper.tex
pdflatex multimodal_sentiment_paper.tex
pdflatex multimodal_sentiment_paper.tex
```

### Option 3: Overleaf
Upload `multimodal_sentiment_paper.tex` and `figures/` folder to Overleaf.

---

## Regenerating Figures

```bash
python generate_paper_figures.py
```

Requires: matplotlib, numpy

---

## Citation

```bibtex
@inproceedings{lil2026multimodal,
  title={Context-Aware Multimodal Sentiment Analysis with Confidence-Filtered Late Fusion},
  author={Lil, Nehan and Sharma, Yuvraj and Reddy, Kousthub Eswar},
  booktitle={University Research Project},
  year={2026}
}
```
