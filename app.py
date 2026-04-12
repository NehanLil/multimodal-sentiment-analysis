"""
Streamlit App — Multimodal Sentiment Analysis
===============================================
Interactive web UI for the multimodal sentiment analysis system.

Features:
  - Text input with real-time normalization preview
  - Optional image upload for multimodal analysis
  - Optional audio upload for speech emotion recognition
  - Sentiment analysis (Positive / Neutral / Negative)
  - Emotion detection (7 emotions)
  - Model comparison (VADER, TextBlob, RoBERTa)
  - Multimodal fusion when image/audio is provided
  - Confidence score visualizations

Run with:
    streamlit run app.py
"""

import streamlit as st
from PIL import Image

# ---------------------------------------------------------------------------
# Page Configuration (must be first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Multimodal Sentiment Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Cache model loading so it only happens once
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading text sentiment model...")
def load_text_sentiment():
    from src.text_sentiment import predict_sentiment
    return predict_sentiment


@st.cache_resource(show_spinner="Loading emotion detection model...")
def load_emotion_model():
    from src.emotion_detection import predict_emotions, EMOTION_EMOJI
    return predict_emotions, EMOTION_EMOJI


@st.cache_resource(show_spinner="Loading BLIP image model...")
def load_image_model():
    from src.image_sentiment import predict_image_sentiment, predict_image_emotions
    return predict_image_sentiment, predict_image_emotions


@st.cache_resource(show_spinner="Loading text normalizer...")
def load_normalizer():
    from src.normalizer import normalize_text
    return normalize_text


@st.cache_resource(show_spinner="Loading fusion module...")
def load_fusion():
    from src.fusion import fuse_multimodal
    return fuse_multimodal


@st.cache_resource(show_spinner="Loading baseline models (VADER, TextBlob)...")
def load_baseline_models():
    from src.baseline_models import predict_sentiment_vader, predict_sentiment_textblob
    return predict_sentiment_vader, predict_sentiment_textblob


@st.cache_resource(show_spinner="Loading audio emotion model...")
def load_audio_model():
    from src.audio_sentiment import (
        predict_audio_emotion, predict_audio_sentiment,
        get_mapped_emotion_scores, AUDIO_EMOTION_EMOJI, AudioProcessingError
    )
    return predict_audio_emotion, predict_audio_sentiment, get_mapped_emotion_scores, AUDIO_EMOTION_EMOJI, AudioProcessingError


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("Settings")

    st.markdown("---")
    st.subheader("Fusion Weights")
    st.caption("Adjust how much each modality contributes before confidence filtering or adaptive reweighting.")

    fusion_strategy_label = st.selectbox(
        "Fusion strategy",
        options=[
            "Confidence-filtered fixed",
            "Adaptive (max confidence)",
            "Adaptive (entropy)",
        ],
        index=0,
        help="The paper default is confidence-filtered fixed fusion with a threshold.",
    )

    min_modality_confidence = st.slider(
        "Min modality confidence",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="Modalities below this confidence are excluded from fusion. Set to 0.0 to disable filtering.",
    )

    text_weight = st.slider(
        "Text weight",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="How much the text model contributes to the fused prediction.",
    )

    image_weight = st.slider(
        "Image weight",
        min_value=0.0,
        max_value=1.0,
        value=0.2,
        step=0.05,
        help="How much the image model contributes (when image is provided).",
    )

    audio_weight = st.slider(
        "Audio weight",
        min_value=0.0,
        max_value=1.0,
        value=0.1,
        step=0.05,
        help="How much the audio model contributes (when audio is provided).",
    )

    st.markdown("---")
    st.subheader("About")
    st.markdown(
        """
        **Multimodal Sentiment Analyzer**

        A university NLP project that combines:
        - Text normalization (rule-based)
        - Sentiment analysis (RoBERTa)
        - Emotion detection (DistilRoBERTa)
        - Image understanding (BLIP)
        - Speech emotion (HuBERT)
        - Confidence-filtered late fusion

        **Models used:**
        - `twitter-roberta-base-sentiment-latest`
        - `emotion-english-distilroberta-base`
        - `blip-image-captioning-base`
        - `hubert-base-superb-er`
        """
    )

# ---------------------------------------------------------------------------
# Main Title
# ---------------------------------------------------------------------------
st.title("Multimodal Sentiment Analyzer")
st.markdown(
    "Analyze the sentiment and emotions of social media text — with optional image and audio inputs."
)
st.markdown("---")

# ---------------------------------------------------------------------------
# Input Section
# ---------------------------------------------------------------------------
col_text, col_media = st.columns([3, 2])

with col_text:
    st.subheader("Enter Text")
    user_text = st.text_area(
        "Paste a tweet, post, or any social media text:",
        height=150,
        placeholder="e.g., OMG this is sooo funny lol #BestDayEver @john",
    )

with col_media:
    st.subheader("Upload Media (Optional)")

    uploaded_image = st.file_uploader(
        "Upload an image:",
        type=["jpg", "jpeg", "png", "webp"],
        key="image_uploader",
    )
    if uploaded_image is not None:
        image = Image.open(uploaded_image).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)
    else:
        image = None

    uploaded_audio = st.file_uploader(
        "Upload audio (speech):",
        type=["wav", "mp3", "ogg", "flac"],
        key="audio_uploader",
    )
    if uploaded_audio is not None:
        st.audio(uploaded_audio, format="audio/wav")

# ---------------------------------------------------------------------------
# Analyze Button
# ---------------------------------------------------------------------------
analyze_clicked = st.button("Analyze", type="primary", use_container_width=True)

if analyze_clicked and user_text.strip():
    strategy_map = {
        "Confidence-filtered fixed": "fixed",
        "Adaptive (max confidence)": "confidence",
        "Adaptive (entropy)": "entropy",
    }
    selected_fusion_strategy = strategy_map[fusion_strategy_label]

    # Load all modules
    normalize_text = load_normalizer()
    predict_sentiment = load_text_sentiment()
    predict_emotions, EMOTION_EMOJI = load_emotion_model()
    fuse_multimodal = load_fusion()
    predict_vader, predict_textblob = load_baseline_models()

    # -----------------------------------------------------------------------
    # Step 1: Normalize Text
    # -----------------------------------------------------------------------
    with st.spinner("Normalizing text..."):
        normalized_text = normalize_text(user_text)

    st.markdown("---")
    st.subheader("Text Normalization")
    col_raw, col_clean = st.columns(2)
    with col_raw:
        st.markdown("**Original Text:**")
        st.info(user_text)
    with col_clean:
        st.markdown("**Normalized Text:**")
        st.success(normalized_text)

    # -----------------------------------------------------------------------
    # Step 2: Text-Based Analysis (All Models)
    # -----------------------------------------------------------------------
    with st.spinner("Analyzing with multiple models..."):
        # Main model (RoBERTa)
        text_sentiment = predict_sentiment(normalized_text)
        text_emotions = predict_emotions(normalized_text)

        # Baseline models
        vader_result = predict_vader(normalized_text)
        textblob_result = predict_textblob(normalized_text)

    st.markdown("---")

    # -----------------------------------------------------------------------
    # Model Comparison Section
    # -----------------------------------------------------------------------
    st.subheader("Model Comparison (Sentiment)")
    st.caption("Comparing different sentiment analysis approaches on the same input.")

    comp_cols = st.columns(3)

    # VADER
    with comp_cols[0]:
        st.markdown("**VADER** (Lexicon-based)")
        vader_color = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}
        vader_icon = vader_color.get(vader_result["label"], "⚪")
        st.metric(
            label="Prediction",
            value=f"{vader_icon} {vader_result['label']}",
            delta=f"{vader_result['score']:.1%}",
        )
        for label, score in sorted(vader_result["scores"].items(), key=lambda x: -x[1]):
            st.progress(score, text=f"{label}: {score:.1%}")

    # TextBlob
    with comp_cols[1]:
        st.markdown("**TextBlob** (Pattern-based)")
        tb_color = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}
        tb_icon = tb_color.get(textblob_result["label"], "⚪")
        st.metric(
            label="Prediction",
            value=f"{tb_icon} {textblob_result['label']}",
            delta=f"{textblob_result['score']:.1%}",
        )
        for label, score in sorted(textblob_result["scores"].items(), key=lambda x: -x[1]):
            st.progress(score, text=f"{label}: {score:.1%}")

    # RoBERTa (Our model)
    with comp_cols[2]:
        st.markdown("**RoBERTa** (Transformer)")
        rob_color = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}
        rob_icon = rob_color.get(text_sentiment["label"], "⚪")
        st.metric(
            label="Prediction",
            value=f"{rob_icon} {text_sentiment['label']}",
            delta=f"{text_sentiment['score']:.1%}",
        )
        for label, score in sorted(text_sentiment["scores"].items(), key=lambda x: -x[1]):
            st.progress(score, text=f"{label}: {score:.1%}")

    # Comparison summary
    with st.expander("Model Comparison Analysis"):
        st.markdown("#### Why Different Models Give Different Results")
        st.markdown("""
        | Model | Type | Strengths | Weaknesses |
        |-------|------|-----------|------------|
        | **VADER** | Lexicon-based | Fast, handles social media well (emojis, slang) | Limited context understanding |
        | **TextBlob** | Pattern-based | Simple, good for general text | Not optimized for social media |
        | **RoBERTa** | Transformer | Best context understanding, trained on tweets | Slower, requires more resources |
        """)

        # Agreement check
        all_labels = [vader_result["label"], textblob_result["label"], text_sentiment["label"]]
        if len(set(all_labels)) == 1:
            st.success(f"All models agree: **{all_labels[0]}**")
        else:
            st.warning(f"Models disagree: VADER={vader_result['label']}, TextBlob={textblob_result['label']}, RoBERTa={text_sentiment['label']}")
            st.info("When models disagree, the transformer model (RoBERTa) is typically most reliable for nuanced social media text.")

    st.markdown("---")

    # -----------------------------------------------------------------------
    # Step 3: Image Analysis (if provided)
    # -----------------------------------------------------------------------
    image_sentiment = None
    image_emotions = None

    if image is not None:
        with st.spinner("Analyzing image with BLIP..."):
            predict_img_sent, predict_img_emo = load_image_model()
            image_sentiment = predict_img_sent(image)
            image_emotions = predict_img_emo(image)

    # -----------------------------------------------------------------------
    # Step 4: Audio Analysis (if provided)
    # -----------------------------------------------------------------------
    audio_sentiment = None
    audio_emotions = None
    audio_emotions_mapped = None

    if uploaded_audio is not None:
        with st.spinner("Analyzing speech emotion..."):
            predict_audio_emo, predict_audio_sent, get_mapped_scores, AUDIO_EMOJI, AudioProcessingError = load_audio_model()
            audio_bytes = uploaded_audio.read()
            uploaded_audio.seek(0)  # Reset for potential re-read

            try:
                audio_emotion_result = predict_audio_emo(audio_bytes)
                audio_sentiment = predict_audio_sent(audio_bytes)
                audio_emotions_mapped = get_mapped_scores(audio_emotion_result)
            except AudioProcessingError as e:
                st.error(f"Audio processing failed: {e}")
                audio_sentiment = None  # Disable audio fusion

        # Display audio analysis (only if successful)
        if audio_sentiment is not None:
            st.subheader("Audio (Speech) Analysis")
            audio_cols = st.columns(2)

            with audio_cols[0]:
                st.markdown("**Detected Speech Emotion:**")
                emo_icon = AUDIO_EMOJI.get(audio_emotion_result["label"], "🎵")
                st.metric(
                    label="Emotion",
                    value=f"{emo_icon} {audio_emotion_result['label'].title()}",
                    delta=f"{audio_emotion_result['score']:.1%}",
                )
                st.caption("Audio emotion scores:")
                for label, score in sorted(audio_emotion_result["scores"].items(), key=lambda x: -x[1])[:5]:
                    emoji = AUDIO_EMOJI.get(label, "")
                    st.progress(score, text=f"{emoji} {label}: {score:.1%}")

            with audio_cols[1]:
                st.markdown("**Derived Sentiment:**")
                sent_color = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}
                sent_icon = sent_color.get(audio_sentiment["label"], "⚪")
                st.metric(
                    label="Sentiment",
                    value=f"{sent_icon} {audio_sentiment['label']}",
                    delta=f"{audio_sentiment['score']:.1%}",
                )
                st.caption("Sentiment derived from speech emotion patterns")
                reliability_state = "Reliable" if audio_sentiment.get("reliable") else "May be filtered"
                st.caption(
                    f"Reliability: {audio_sentiment.get('reliability_score', 0.0):.1%} "
                    f"({reliability_state})"
                )
                for label, score in sorted(audio_sentiment["scores"].items(), key=lambda x: -x[1]):
                    st.progress(score, text=f"{label}: {score:.1%}")

            st.markdown("---")

    # -----------------------------------------------------------------------
    # Step 5: Multimodal Fusion (if any additional modality)
    # -----------------------------------------------------------------------
    has_image = image is not None
    has_audio = audio_sentiment is not None  # Only true if audio processed successfully

    if has_image or has_audio:
        st.subheader("Multimodal Fusion Results")

        # Determine which modalities we have
        modality_list = ["Text"]
        if has_image:
            modality_list.append("Image")
        if has_audio:
            modality_list.append("Audio")

        st.caption(f"Combining: {' + '.join(modality_list)}")

        # Perform fusion
        fused_sentiment = fuse_multimodal(
            text_scores=text_sentiment["scores"],
            image_scores=image_sentiment["scores"] if has_image else None,
            audio_scores=audio_sentiment["scores"] if has_audio else None,
            fusion_strategy=selected_fusion_strategy,
            base_text_weight=text_weight,
            base_image_weight=image_weight,
            base_audio_weight=audio_weight,
            image_confidence=image_sentiment.get("caption_confidence") if has_image else None,
            audio_confidence=audio_sentiment.get("reliability_score") if has_audio else None,
            min_modality_confidence=min_modality_confidence,
            score_type="sentiment",
        )

        fused_emotions = fuse_multimodal(
            text_scores=text_emotions["scores"],
            image_scores=image_emotions["scores"] if has_image else None,
            audio_scores=audio_emotions_mapped if has_audio else None,
            fusion_strategy=selected_fusion_strategy,
            base_text_weight=text_weight,
            base_image_weight=image_weight,
            base_audio_weight=audio_weight,
            image_confidence=image_sentiment.get("caption_confidence") if has_image else None,
            audio_confidence=audio_sentiment.get("reliability_score") if has_audio else None,
            min_modality_confidence=min_modality_confidence,
            score_type="emotion",
        )

        if fused_sentiment.get("skipped_modalities"):
            st.warning(
                "Confidence filtering skipped: "
                + ", ".join(fused_sentiment["skipped_modalities"])
            )

        # Display fused results
        fused_cols = st.columns(3)

        with fused_cols[0]:
            sentiment_color = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}
            icon = sentiment_color.get(fused_sentiment["label"], "⚪")
            st.metric(
                label="Fused Sentiment",
                value=f"{icon} {fused_sentiment['label']}",
                delta=f"{fused_sentiment['score']:.1%} confidence",
            )
            st.caption("Sentiment Scores (Fused):")
            for label, score in sorted(fused_sentiment["scores"].items(), key=lambda x: -x[1]):
                st.progress(score, text=f"{label}: {score:.1%}")

        with fused_cols[1]:
            emo_icon = EMOTION_EMOJI.get(fused_emotions["label"], "❓")
            st.metric(
                label="Fused Emotion",
                value=f"{emo_icon} {fused_emotions['label'].title()}",
                delta=f"{fused_emotions['score']:.1%} confidence",
            )
            st.caption("Emotion Scores (Fused):")
            for label, score in sorted(fused_emotions["scores"].items(), key=lambda x: -x[1]):
                emoji_icon = EMOTION_EMOJI.get(label, "")
                st.progress(score, text=f"{emoji_icon} {label}: {score:.1%}")

        with fused_cols[2]:
            st.markdown("**Fusion Strategy:**")
            st.write(fusion_strategy_label)
            st.caption(f"Minimum modality confidence: {min_modality_confidence:.0%}")
            st.markdown("---")
            st.markdown("**Fusion Weights Used:**")
            for modality, weight in fused_sentiment["weights"].items():
                st.write(f"{modality.title()}: **{weight:.0%}**")
            st.markdown("---")
            st.markdown("**Individual Predictions:**")
            st.write(f"Text: {text_sentiment['label']}")
            if has_image:
                st.write(f"Image: {image_sentiment['label']}")
                if "caption" in image_sentiment:
                    st.caption(f"*\"{image_sentiment['caption']}\"*")
            if has_audio:
                st.write(f"Audio: {audio_sentiment['label']}")

        # Detailed breakdown expander
        with st.expander("Detailed Breakdown by Modality"):
            st.markdown("#### Sentiment Comparison")
            detail_cols = st.columns(len(modality_list) + 1)

            with detail_cols[0]:
                st.markdown("**Text Model:**")
                for label, score in text_sentiment["scores"].items():
                    st.progress(score, text=f"{label}: {score:.1%}")

            col_idx = 1
            if has_image:
                with detail_cols[col_idx]:
                    st.markdown("**Image Model (BLIP):**")
                    if "caption" in image_sentiment:
                        st.caption(f"Caption: \"{image_sentiment['caption']}\"")
                    for label, score in image_sentiment["scores"].items():
                        st.progress(score, text=f"{label}: {score:.1%}")
                col_idx += 1

            if has_audio:
                with detail_cols[col_idx]:
                    st.markdown("**Audio Model:**")
                    for label, score in audio_sentiment["scores"].items():
                        st.progress(score, text=f"{label}: {score:.1%}")
                col_idx += 1

            with detail_cols[col_idx]:
                st.markdown("**Fused:**")
                for label, score in fused_sentiment["scores"].items():
                    st.progress(score, text=f"{label}: {score:.1%}")

    else:
        # -------------------------------------------------------------------
        # Text-Only Results (no image or audio)
        # -------------------------------------------------------------------
        st.subheader("Analysis Results (Text Only)")

        col1, col2 = st.columns(2)

        # --- SENTIMENT ---
        with col1:
            sentiment_color = {"Positive": "🟢", "Neutral": "🟡", "Negative": "🔴"}
            icon = sentiment_color.get(text_sentiment["label"], "⚪")
            st.metric(
                label="Sentiment",
                value=f"{icon} {text_sentiment['label']}",
                delta=f"{text_sentiment['score']:.1%} confidence",
            )
            st.caption("Sentiment Score Breakdown:")
            for label, score in sorted(text_sentiment["scores"].items(), key=lambda x: -x[1]):
                st.progress(score, text=f"{label}: {score:.1%}")

        # --- EMOTIONS ---
        with col2:
            emo_icon = EMOTION_EMOJI.get(text_emotions["label"], "❓")
            st.metric(
                label="Dominant Emotion",
                value=f"{emo_icon} {text_emotions['label'].title()}",
                delta=f"{text_emotions['score']:.1%} confidence",
            )
            st.caption("Emotion Score Breakdown:")
            for label, score in sorted(text_emotions["scores"].items(), key=lambda x: -x[1]):
                emoji_icon = EMOTION_EMOJI.get(label, "")
                st.progress(score, text=f"{emoji_icon} {label}: {score:.1%}")

        st.info("Upload an image or audio file to enable multimodal analysis!")

elif analyze_clicked:
    st.warning("Please enter some text to analyze.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray; font-size: 0.85em;'>"
    "Multimodal Social Media Text Normalization and Sentiment Analysis"
    " · University NLP Project · 2026"
    "</div>",
    unsafe_allow_html=True,
)
