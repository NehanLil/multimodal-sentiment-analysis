"""
Streamlit App — Multimodal Sentiment Analysis
===============================================
Interactive web UI for the multimodal sentiment analysis system.

Features:
  - Text input with real-time normalization preview
  - Optional image upload for multimodal analysis
  - Sentiment analysis (Positive / Neutral / Negative)
  - Emotion detection (7 emotions)
  - Multimodal fusion when image is provided
  - Confidence score visualizations
  - Side-by-side raw vs. normalized text comparison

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


@st.cache_resource(show_spinner="Loading CLIP image model...")
def load_image_model():
    from src.image_sentiment import predict_image_sentiment, predict_image_emotions
    return predict_image_sentiment, predict_image_emotions


@st.cache_resource(show_spinner="Loading text normalizer...")
def load_normalizer():
    from src.normalizer import normalize_text
    return normalize_text


@st.cache_resource(show_spinner="Loading fusion module...")
def load_fusion():
    from src.fusion import fuse_sentiment, fuse_emotions
    return fuse_sentiment, fuse_emotions


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Settings")

    st.markdown("---")
    st.subheader("Fusion Weights")
    st.caption("Adjust how much each modality contributes to the final prediction when an image is provided.")
    text_weight = st.slider(
        "Text weight",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        help="How much the text model contributes to the fused prediction.",
    )
    image_weight = round(1.0 - text_weight, 2)
    st.write(f"Image weight: **{image_weight}**")

    st.markdown("---")
    st.subheader("About")
    st.markdown(
        """
        **Multimodal Sentiment Analyzer**

        A university NLP project that combines:
        - 📝 Text normalization (rule-based)
        - 🧠 Sentiment analysis (RoBERTa)
        - 💭 Emotion detection (DistilRoBERTa)
        - 🖼️ Image understanding (CLIP)
        - 🔗 Multimodal fusion (weighted average)

        **Models used:**
        - `twitter-roberta-base-sentiment-latest`
        - `emotion-english-distilroberta-base`
        - `clip-vit-base-patch32`
        """
    )

# ---------------------------------------------------------------------------
# Main Title
# ---------------------------------------------------------------------------
st.title("🔍 Multimodal Sentiment Analyzer")
st.markdown(
    "Analyze the sentiment and emotions of social media text — optionally with an image."
)
st.markdown("---")

# ---------------------------------------------------------------------------
# Input Section
# ---------------------------------------------------------------------------
col_text, col_image = st.columns([3, 2])

with col_text:
    st.subheader("📝 Enter Text")
    user_text = st.text_area(
        "Paste a tweet, post, or any social media text:",
        height=150,
        placeholder="e.g., OMG 😂😂 this is sooo funny lol #BestDayEver @john",
    )

with col_image:
    st.subheader("🖼️ Upload Image (Optional)")
    uploaded_file = st.file_uploader(
        "Upload an image to enable multimodal analysis:",
        type=["jpg", "jpeg", "png", "webp"],
    )
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)
    else:
        image = None

# ---------------------------------------------------------------------------
# Analyze Button
# ---------------------------------------------------------------------------
analyze_clicked = st.button("🚀 Analyze", type="primary", use_container_width=True)

if analyze_clicked and user_text.strip():
    # Load all modules
    normalize_text = load_normalizer()
    predict_sentiment = load_text_sentiment()
    predict_emotions, EMOTION_EMOJI = load_emotion_model()
    fuse_sentiment, fuse_emotions = load_fusion()

    # -----------------------------------------------------------------------
    # Step 1: Normalize Text
    # -----------------------------------------------------------------------
    with st.spinner("Normalizing text..."):
        normalized_text = normalize_text(user_text)

    st.markdown("---")
    st.subheader("📋 Text Normalization")
    col_raw, col_clean = st.columns(2)
    with col_raw:
        st.markdown("**Original Text:**")
        st.info(user_text)
    with col_clean:
        st.markdown("**Normalized Text:**")
        st.success(normalized_text)

    # -----------------------------------------------------------------------
    # Step 2: Text-Based Analysis
    # -----------------------------------------------------------------------
    with st.spinner("Analyzing text sentiment & emotions..."):
        text_sentiment = predict_sentiment(normalized_text)
        text_emotions = predict_emotions(normalized_text)

    st.markdown("---")

    # -----------------------------------------------------------------------
    # Step 3: Image Analysis (if image provided)
    # -----------------------------------------------------------------------
    if image is not None:
        with st.spinner("Analyzing image with CLIP..."):
            predict_img_sent, predict_img_emo = load_image_model()
            image_sentiment = predict_img_sent(image)
            image_emotions = predict_img_emo(image)

        # -------------------------------------------------------------------
        # Step 4: Fusion
        # -------------------------------------------------------------------
        with st.spinner("Fusing text and image predictions..."):
            fused_sentiment = fuse_sentiment(
                text_sentiment["scores"],
                image_sentiment["scores"],
                text_weight=text_weight,
                image_weight=image_weight,
            )
            fused_emotions = fuse_emotions(
                text_emotions["scores"],
                image_emotions["scores"],
                text_weight=text_weight,
                image_weight=image_weight,
            )

        # -------------------------------------------------------------------
        # Display: Fused Results (3-column layout)
        # -------------------------------------------------------------------
        st.subheader("🔗 Multimodal Results (Text + Image Fused)")

        col_f1, col_f2, col_f3 = st.columns(3)

        # --- FUSED SENTIMENT ---
        with col_f1:
            sentiment_color = {
                "Positive": "🟢",
                "Neutral": "🟡",
                "Negative": "🔴",
            }
            icon = sentiment_color.get(fused_sentiment["label"], "⚪")
            st.metric(
                label="Fused Sentiment",
                value=f"{icon} {fused_sentiment['label']}",
                delta=f"{fused_sentiment['score']:.1%} confidence",
            )
            st.caption("Sentiment Scores (Fused):")
            for label, score in sorted(fused_sentiment["scores"].items(), key=lambda x: -x[1]):
                st.progress(score, text=f"{label}: {score:.1%}")

        # --- FUSED EMOTION ---
        with col_f2:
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

        # --- WEIGHT INFO ---
        with col_f3:
            st.markdown("**Fusion Weights:**")
            st.write(f"📝 Text: **{text_weight:.0%}**")
            st.write(f"🖼️ Image: **{image_weight:.0%}**")
            st.markdown("---")
            st.markdown("**Individual Predictions:**")
            st.write(f"Text Sentiment → {text_sentiment['label']}")
            st.write(f"Image Sentiment → {image_sentiment['label']}")
            st.write(f"Text Emotion → {text_emotions['label']}")
            st.write(f"Image Emotion → {image_emotions['label']}")

        # -------------------------------------------------------------------
        # Detailed Breakdown (Expandable)
        # -------------------------------------------------------------------
        with st.expander("📊 Detailed Breakdown (Text vs Image vs Fused)"):
            st.markdown("#### Sentiment Comparison")
            detail_cols = st.columns(3)
            with detail_cols[0]:
                st.markdown("**Text Model:**")
                for label, score in text_sentiment["scores"].items():
                    st.progress(score, text=f"{label}: {score:.1%}")
            with detail_cols[1]:
                st.markdown("**Image Model (CLIP):**")
                for label, score in image_sentiment["scores"].items():
                    st.progress(score, text=f"{label}: {score:.1%}")
            with detail_cols[2]:
                st.markdown("**Fused:**")
                for label, score in fused_sentiment["scores"].items():
                    st.progress(score, text=f"{label}: {score:.1%}")

            st.markdown("#### Emotion Comparison")
            detail_cols2 = st.columns(3)
            with detail_cols2[0]:
                st.markdown("**Text Model:**")
                for label, score in sorted(text_emotions["scores"].items(), key=lambda x: -x[1]):
                    st.progress(score, text=f"{EMOTION_EMOJI.get(label, '')} {label}: {score:.1%}")
            with detail_cols2[1]:
                st.markdown("**Image Model (CLIP):**")
                for label, score in sorted(image_emotions["scores"].items(), key=lambda x: -x[1]):
                    st.progress(score, text=f"{EMOTION_EMOJI.get(label, '')} {label}: {score:.1%}")
            with detail_cols2[2]:
                st.markdown("**Fused:**")
                for label, score in sorted(fused_emotions["scores"].items(), key=lambda x: -x[1]):
                    st.progress(score, text=f"{EMOTION_EMOJI.get(label, '')} {label}: {score:.1%}")

    else:
        # -------------------------------------------------------------------
        # Text-Only Results (no image)
        # -------------------------------------------------------------------
        st.subheader("📊 Analysis Results (Text Only)")

        col1, col2 = st.columns(2)

        # --- SENTIMENT ---
        with col1:
            sentiment_color = {
                "Positive": "🟢",
                "Neutral": "🟡",
                "Negative": "🔴",
            }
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

        st.info("💡 **Tip:** Upload an image to enable multimodal analysis with CLIP!")

elif analyze_clicked:
    st.warning("⚠️ Please enter some text to analyze.")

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
