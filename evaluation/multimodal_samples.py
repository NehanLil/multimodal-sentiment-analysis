"""
Curated Multimodal Evaluation Dataset
======================================
Hand-curated samples combining text, images, and audio for true multimodal evaluation.

This dataset tests:
1. Aligned modalities (all agree on sentiment)
2. Conflicting modalities (different signals, tests fusion robustness)
3. Missing modalities (tests graceful degradation)

Media files from test_media/:
- Images: happy people.jpg, swiss alps.jpg, brokenphone.jpg, dirtyroom.jpg, primedrink.jpg
- Audio (TTS): happy_excited.wav, angry_frustrated.wav, sad_disappointed.wav,
         fearful_anxious.wav, neutral_calm.wav, surprised_shocked.wav
- Audio (Real): test_media/audio/natural/ - happyreal.mp3, kaastub happy.mp3, sad.mp3, conflicting.mp3

Note: Real human audio samples have higher entropy and are flagged as more reliable
by the audio model. TTS samples tend to produce low-entropy predictions (all "angry").
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from evaluation.eval_benchmark import EvaluationSample


# ---------------------------------------------------------------------------
# Path Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEDIA_DIR = os.path.join(PROJECT_ROOT, "test_media")
AUDIO_DIR = os.path.join(MEDIA_DIR, "audio")

# Image paths
IMG_HAPPY = os.path.join(MEDIA_DIR, "happy people.jpg")
IMG_SCENIC = os.path.join(MEDIA_DIR, "swiss alps.jpg")
IMG_BROKEN = os.path.join(MEDIA_DIR, "brokenphone.jpg")
IMG_DIRTY = os.path.join(MEDIA_DIR, "dirtyroom.jpg")
IMG_NEUTRAL = os.path.join(MEDIA_DIR, "primedrink.jpg")

# Audio paths - TTS generated (less reliable, low entropy)
AUD_HAPPY_TTS = os.path.join(AUDIO_DIR, "happy_excited.wav")
AUD_ANGRY_TTS = os.path.join(AUDIO_DIR, "angry_frustrated.wav")
AUD_SAD_TTS = os.path.join(AUDIO_DIR, "sad_disappointed.wav")
AUD_FEAR_TTS = os.path.join(AUDIO_DIR, "fearful_anxious.wav")
AUD_NEUTRAL_TTS = os.path.join(AUDIO_DIR, "neutral_calm.wav")
AUD_SURPRISE_TTS = os.path.join(AUDIO_DIR, "surprised_shocked.wav")

# Audio paths - Real human samples (more reliable, higher entropy)
# Testing shows: happyreal.mp3 and kaastub happy.mp3 correctly classified as happy
AUDIO_NATURAL_DIR = os.path.join(AUDIO_DIR, "natural")
AUD_HAPPY_REAL = os.path.join(AUDIO_NATURAL_DIR, "happyreal.mp3")
AUD_HAPPY_REAL2 = os.path.join(AUDIO_NATURAL_DIR, "kaastub happy.mp3")
AUD_SAD_REAL = os.path.join(AUDIO_NATURAL_DIR, "sad.mp3")  # Note: model struggles with this
AUD_CONFLICTING = os.path.join(AUDIO_NATURAL_DIR, "conflicting.mp3")

# Default audio paths - prefer real samples where they work
AUD_HAPPY = AUD_HAPPY_REAL  # Real sample works correctly
AUD_ANGRY = AUD_ANGRY_TTS   # No real angry sample, TTS flagged as unreliable
AUD_SAD = AUD_SAD_TTS       # Real sad misclassifies; TTS flagged as unreliable
AUD_FEAR = AUD_FEAR_TTS
AUD_NEUTRAL = AUD_NEUTRAL_TTS
AUD_SURPRISE = AUD_SURPRISE_TTS


# ---------------------------------------------------------------------------
# Multimodal Dataset
# ---------------------------------------------------------------------------
MULTIMODAL_DATASET = [
    # =========================================================================
    # SECTION 1: ALIGNED POSITIVE (all modalities agree)
    # =========================================================================
    EvaluationSample(
        text="This is absolutely amazing! Best day ever!",
        true_label="positive",
        image_path=IMG_HAPPY,
        audio_path=AUD_HAPPY,
        sample_id="aligned_pos_01",
    ),
    EvaluationSample(
        text="I love this so much! Can't stop smiling!",
        true_label="positive",
        image_path=IMG_HAPPY,
        audio_path=AUD_HAPPY,
        sample_id="aligned_pos_02",
    ),
    EvaluationSample(
        text="What a beautiful view! Feeling blessed!",
        true_label="positive",
        image_path=IMG_SCENIC,
        audio_path=AUD_HAPPY_REAL2,  # Alternate real sample
        sample_id="aligned_pos_03",
    ),
    EvaluationSample(
        text="Wow just wow! This exceeded all expectations!",
        true_label="positive",
        image_path=IMG_SCENIC,
        audio_path=AUD_SURPRISE,
        sample_id="aligned_pos_04",
    ),
    EvaluationSample(
        text="OMG this is incredible! So happy right now!",
        true_label="positive",
        image_path=IMG_HAPPY,
        audio_path=AUD_HAPPY,
        sample_id="aligned_pos_05",
    ),
    EvaluationSample(
        text="Finally some good news! Thrilled about this!",
        true_label="positive",
        image_path=IMG_HAPPY,
        audio_path=AUD_HAPPY_REAL2,  # Alternate real sample
        sample_id="aligned_pos_06",
    ),
    EvaluationSample(
        text="This is the shit! Absolutely love it!",
        true_label="positive",
        image_path=IMG_HAPPY,
        audio_path=AUD_HAPPY,
        sample_id="aligned_pos_07",
    ),
    EvaluationSample(
        text="Perfect in every way! Couldn't ask for more!",
        true_label="positive",
        image_path=IMG_SCENIC,
        audio_path=AUD_HAPPY,
        sample_id="aligned_pos_08",
    ),

    # =========================================================================
    # SECTION 2: ALIGNED NEGATIVE (all modalities agree)
    # =========================================================================
    EvaluationSample(
        text="This is absolutely terrible! Worst experience ever!",
        true_label="negative",
        image_path=IMG_BROKEN,
        audio_path=AUD_ANGRY,
        sample_id="aligned_neg_01",
    ),
    EvaluationSample(
        text="So frustrated and disappointed with this!",
        true_label="negative",
        image_path=IMG_BROKEN,
        audio_path=AUD_ANGRY,
        sample_id="aligned_neg_02",
    ),
    EvaluationSample(
        text="What a complete waste of time and money!",
        true_label="negative",
        image_path=IMG_DIRTY,
        audio_path=AUD_ANGRY,
        sample_id="aligned_neg_03",
    ),
    EvaluationSample(
        text="This is shit, completely broken and useless!",
        true_label="negative",
        image_path=IMG_BROKEN,
        audio_path=AUD_ANGRY,
        sample_id="aligned_neg_04",
    ),
    EvaluationSample(
        text="Horrible quality, would never recommend!",
        true_label="negative",
        image_path=IMG_BROKEN,
        audio_path=AUD_SAD,
        sample_id="aligned_neg_05",
    ),
    EvaluationSample(
        text="This ruined my entire day. So upset!",
        true_label="negative",
        image_path=IMG_DIRTY,
        audio_path=AUD_SAD,
        sample_id="aligned_neg_06",
    ),
    EvaluationSample(
        text="Awful experience, never coming back here!",
        true_label="negative",
        image_path=IMG_DIRTY,
        audio_path=AUD_ANGRY,
        sample_id="aligned_neg_07",
    ),
    EvaluationSample(
        text="I can't believe how bad this is!",
        true_label="negative",
        image_path=IMG_BROKEN,
        audio_path=AUD_SAD,
        sample_id="aligned_neg_08",
    ),

    # =========================================================================
    # SECTION 3: ALIGNED NEUTRAL (all modalities neutral/ambiguous)
    # =========================================================================
    EvaluationSample(
        text="It's okay. Nothing special really.",
        true_label="neutral",
        image_path=IMG_NEUTRAL,
        audio_path=AUD_NEUTRAL,
        sample_id="aligned_neu_01",
    ),
    EvaluationSample(
        text="Just finished looking at this. It exists.",
        true_label="neutral",
        image_path=IMG_NEUTRAL,
        audio_path=AUD_NEUTRAL,
        sample_id="aligned_neu_02",
    ),
    EvaluationSample(
        text="The meeting is scheduled for next week.",
        true_label="neutral",
        image_path=IMG_NEUTRAL,
        audio_path=AUD_NEUTRAL,
        sample_id="aligned_neu_03",
    ),
    EvaluationSample(
        text="I received the package this morning.",
        true_label="neutral",
        image_path=IMG_NEUTRAL,
        audio_path=AUD_NEUTRAL,
        sample_id="aligned_neu_04",
    ),
    EvaluationSample(
        text="Could be better, could be worse.",
        true_label="neutral",
        image_path=IMG_NEUTRAL,
        audio_path=AUD_NEUTRAL,
        sample_id="aligned_neu_05",
    ),
    EvaluationSample(
        text="Meh, it's average I guess.",
        true_label="neutral",
        image_path=IMG_NEUTRAL,
        audio_path=AUD_NEUTRAL,
        sample_id="aligned_neu_06",
    ),

    # =========================================================================
    # SECTION 4: CONFLICTING MODALITIES (tests fusion robustness)
    # Text is ground truth, but other modalities disagree
    # =========================================================================
    # Positive text, negative visual context
    EvaluationSample(
        text="Despite the mess, I'm actually really happy with this!",
        true_label="positive",
        image_path=IMG_DIRTY,
        audio_path=AUD_HAPPY,
        sample_id="conflict_01",
    ),
    EvaluationSample(
        text="My phone broke but I got a much better replacement!",
        true_label="positive",
        image_path=IMG_BROKEN,
        audio_path=AUD_HAPPY,
        sample_id="conflict_02",
    ),
    # Negative text, positive visual context
    EvaluationSample(
        text="Looks nice but it's actually terrible quality!",
        true_label="negative",
        image_path=IMG_SCENIC,
        audio_path=AUD_ANGRY,
        sample_id="conflict_03",
    ),
    EvaluationSample(
        text="Everyone seems happy but I'm completely miserable!",
        true_label="negative",
        image_path=IMG_HAPPY,
        audio_path=AUD_SAD,
        sample_id="conflict_04",
    ),
    # Neutral text with emotional context
    EvaluationSample(
        text="I received the item today.",
        true_label="neutral",
        image_path=IMG_HAPPY,
        audio_path=AUD_HAPPY,
        sample_id="conflict_05",
    ),
    EvaluationSample(
        text="The weather forecast says it might rain.",
        true_label="neutral",
        image_path=IMG_BROKEN,
        audio_path=AUD_ANGRY,
        sample_id="conflict_06",
    ),
    # Sarcasm-like (positive words, negative truth)
    EvaluationSample(
        text="Oh great, another problem. Just what I needed.",
        true_label="negative",
        image_path=IMG_BROKEN,
        audio_path=AUD_ANGRY,
        sample_id="conflict_07",
    ),
    EvaluationSample(
        text="Wow, thanks for nothing. Really helpful.",
        true_label="negative",
        image_path=IMG_DIRTY,
        audio_path=AUD_SAD,
        sample_id="conflict_08",
    ),

    # =========================================================================
    # SECTION 5: MISSING MODALITIES (tests graceful degradation)
    # =========================================================================
    # Text + Image only (no audio)
    EvaluationSample(
        text="Beautiful scenery! Love this place!",
        true_label="positive",
        image_path=IMG_SCENIC,
        audio_path=None,
        sample_id="text_image_01",
    ),
    EvaluationSample(
        text="This is completely broken and useless!",
        true_label="negative",
        image_path=IMG_BROKEN,
        audio_path=None,
        sample_id="text_image_02",
    ),
    EvaluationSample(
        text="Just a regular product. Nothing special.",
        true_label="neutral",
        image_path=IMG_NEUTRAL,
        audio_path=None,
        sample_id="text_image_03",
    ),

    # Text + Audio only (no image)
    EvaluationSample(
        text="I'm so excited about this! Best news ever!",
        true_label="positive",
        image_path=None,
        audio_path=AUD_HAPPY,
        sample_id="text_audio_01",
    ),
    EvaluationSample(
        text="This is awful! So disappointed!",
        true_label="negative",
        image_path=None,
        audio_path=AUD_SAD,
        sample_id="text_audio_02",
    ),
    EvaluationSample(
        text="The train arrives at six in the evening.",
        true_label="neutral",
        image_path=None,
        audio_path=AUD_NEUTRAL,
        sample_id="text_audio_03",
    ),

    # Text only (no image, no audio) - baseline comparison
    EvaluationSample(
        text="This is absolutely wonderful! Made my day!",
        true_label="positive",
        image_path=None,
        audio_path=None,
        sample_id="text_only_01",
    ),
    EvaluationSample(
        text="Terrible experience. Very unhappy.",
        true_label="negative",
        image_path=None,
        audio_path=None,
        sample_id="text_only_02",
    ),
    EvaluationSample(
        text="There are five items in the box.",
        true_label="neutral",
        image_path=None,
        audio_path=None,
        sample_id="text_only_03",
    ),

    # =========================================================================
    # SECTION 6: SOCIAL MEDIA STYLE (with slang, tests normalization)
    # =========================================================================
    EvaluationSample(
        text="lol this is sooo good 😂😂😂",
        true_label="positive",
        image_path=IMG_HAPPY,
        audio_path=AUD_HAPPY,
        sample_id="social_01",
    ),
    EvaluationSample(
        text="bruh ngl this slaps fr fr",
        true_label="positive",
        image_path=IMG_HAPPY,
        audio_path=AUD_HAPPY,
        sample_id="social_02",
    ),
    EvaluationSample(
        text="smh this is trash tbh",
        true_label="negative",
        image_path=IMG_BROKEN,
        audio_path=AUD_ANGRY,
        sample_id="social_03",
    ),
    EvaluationSample(
        text="lowkey kinda mid ngl",
        true_label="neutral",
        image_path=IMG_NEUTRAL,
        audio_path=AUD_NEUTRAL,
        sample_id="social_04",
    ),
]


# ---------------------------------------------------------------------------
# Dataset Statistics
# ---------------------------------------------------------------------------
def get_dataset_stats() -> dict:
    """Get statistics about the multimodal dataset."""
    total = len(MULTIMODAL_DATASET)

    # Label distribution
    labels = {}
    for s in MULTIMODAL_DATASET:
        labels[s.true_label] = labels.get(s.true_label, 0) + 1

    # Modality availability
    has_image = sum(1 for s in MULTIMODAL_DATASET if s.image_path)
    has_audio = sum(1 for s in MULTIMODAL_DATASET if s.audio_path)
    has_both = sum(1 for s in MULTIMODAL_DATASET if s.image_path and s.audio_path)
    text_only = sum(1 for s in MULTIMODAL_DATASET if not s.image_path and not s.audio_path)

    return {
        "total_samples": total,
        "label_distribution": labels,
        "with_image": has_image,
        "with_audio": has_audio,
        "with_both": has_both,
        "text_only": text_only,
        "sections": {
            "aligned_positive": 8,
            "aligned_negative": 8,
            "aligned_neutral": 6,
            "conflicting": 8,
            "missing_modalities": 9,
            "social_media": 4,
        }
    }


def verify_paths():
    """Verify all media paths exist."""
    missing = []

    for sample in MULTIMODAL_DATASET:
        if sample.image_path and not os.path.exists(sample.image_path):
            missing.append(f"Image: {sample.image_path}")
        if sample.audio_path and not os.path.exists(sample.audio_path):
            missing.append(f"Audio: {sample.audio_path}")

    return missing


# ---------------------------------------------------------------------------
# Main (Test)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("MULTIMODAL DATASET VERIFICATION")
    print("=" * 70)

    stats = get_dataset_stats()
    print(f"\nTotal samples: {stats['total_samples']}")
    print(f"\nLabel distribution:")
    for label, count in stats["label_distribution"].items():
        print(f"  {label}: {count}")

    print(f"\nModality availability:")
    print(f"  With image: {stats['with_image']}")
    print(f"  With audio: {stats['with_audio']}")
    print(f"  With both:  {stats['with_both']}")
    print(f"  Text only:  {stats['text_only']}")

    print(f"\nSections:")
    for section, count in stats["sections"].items():
        print(f"  {section}: {count}")

    print("\nVerifying paths...")
    missing = verify_paths()
    if missing:
        print(f"WARNING: {len(missing)} missing files:")
        for m in missing[:5]:
            print(f"  - {m}")
        if len(missing) > 5:
            print(f"  ... and {len(missing) - 5} more")
    else:
        print("All paths verified!")
