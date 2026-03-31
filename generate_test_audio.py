"""
Test Audio Generator
====================
Downloads sample emotional speech audio files for testing the audio sentiment module.

Uses free samples from public sources and can also generate TTS audio.
"""

import os
import urllib.request
from pathlib import Path

# Output directory
AUDIO_DIR = Path(__file__).parent / "test_media" / "audio"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Sample audio URLs (these are from free/public sources)
# Using Librivox and other CC0/public domain sources for speech samples
SAMPLE_URLS = {
    # These are placeholder URLs - we'll generate TTS instead
}


def generate_tts_samples():
    """
    Generate test audio samples using text-to-speech.
    Uses edge-tts for better quality if available, falls back to gTTS.
    """
    samples = [
        ("happy_excited.wav", "Oh my god, this is absolutely amazing! I'm so happy right now! This is the best day ever!"),
        ("angry_frustrated.wav", "This is absolutely unacceptable! I can't believe this happened! I'm so angry!"),
        ("sad_disappointed.wav", "I'm so sad about this. Everything feels hopeless. I just don't know what to do anymore."),
        ("fearful_anxious.wav", "I'm really scared right now. Something terrible might happen. I don't feel safe at all."),
        ("neutral_calm.wav", "The weather today is partly cloudy with temperatures around twenty degrees. Traffic is normal."),
        ("surprised_shocked.wav", "What! I can't believe it! This is so unexpected! I never saw this coming!"),
    ]

    try:
        # Try edge-tts first (better quality, more natural)
        import asyncio
        import edge_tts

        async def generate_edge_tts(text: str, output_path: str):
            communicate = edge_tts.Communicate(text, "en-US-JennyNeural")
            await communicate.save(output_path)

        print("Using edge-tts for high-quality speech synthesis...")
        for filename, text in samples:
            output_path = AUDIO_DIR / filename
            if not output_path.exists():
                print(f"  Generating: {filename}")
                asyncio.run(generate_edge_tts(text, str(output_path)))
            else:
                print(f"  Skipping (exists): {filename}")

        print("\nGenerated samples using edge-tts!")
        return True

    except ImportError:
        pass

    try:
        # Fall back to gTTS
        from gtts import gTTS
        import io
        from pydub import AudioSegment

        print("Using gTTS for speech synthesis...")
        for filename, text in samples:
            output_path = AUDIO_DIR / filename
            if not output_path.exists():
                print(f"  Generating: {filename}")
                tts = gTTS(text=text, lang='en')
                mp3_path = str(output_path).replace('.wav', '.mp3')
                tts.save(mp3_path)
                # Convert to WAV if pydub available
                try:
                    audio = AudioSegment.from_mp3(mp3_path)
                    audio.export(str(output_path), format="wav")
                    os.remove(mp3_path)
                except:
                    # Keep as MP3 if conversion fails
                    os.rename(mp3_path, str(output_path).replace('.wav', '.mp3'))
            else:
                print(f"  Skipping (exists): {filename}")

        print("\nGenerated samples using gTTS!")
        return True

    except ImportError:
        pass

    print("Neither edge-tts nor gTTS is installed.")
    print("Install one with: pip install edge-tts  OR  pip install gTTS pydub")
    return False


def download_ravdess_samples():
    """
    Download a few sample files from RAVDESS dataset hosted on various mirrors.
    RAVDESS = Ryerson Audio-Visual Database of Emotional Speech and Song
    """
    # RAVDESS is hosted on Zenodo, but direct file download requires auth
    # Instead, we'll point users to the dataset
    print("\nRAVDESS Dataset (recommended for real emotional speech):")
    print("  Download from: https://zenodo.org/record/1188976")
    print("  This is the actual dataset the Wav2Vec2 model was trained on.")
    print("  Download a few .wav files and place them in: test_media/audio/")
    print()


def create_sample_info():
    """Create an info file about the test samples."""
    info_path = AUDIO_DIR / "README.txt"
    info_content = """
Test Audio Samples for Speech Emotion Recognition
==================================================

These audio files are for testing the multimodal sentiment analysis system.

Generated Samples (TTS):
- happy_excited.wav    - Excited, joyful speech
- angry_frustrated.wav - Angry, frustrated speech
- sad_disappointed.wav - Sad, melancholic speech
- fearful_anxious.wav  - Fearful, anxious speech
- neutral_calm.wav     - Neutral, factual speech
- surprised_shocked.wav - Surprised, shocked speech

Note: TTS-generated audio may not have strong emotional prosody.
For better results, use real emotional speech from RAVDESS dataset
or record your own voice with genuine emotion.

RAVDESS Dataset:
Download from https://zenodo.org/record/1188976
The Wav2Vec2 emotion model was trained on this dataset.

Recording Your Own:
Use your phone or computer to record yourself speaking
with different emotions. Save as WAV or MP3 format.
"""
    with open(info_path, 'w') as f:
        f.write(info_content)
    print(f"Created: {info_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("Test Audio Generator for Speech Emotion Recognition")
    print("=" * 60)
    print()

    # Try to generate TTS samples
    success = generate_tts_samples()

    if not success:
        print("\nAlternative: Record your own audio!")
        print("  - Use your phone or computer microphone")
        print("  - Speak with clear emotion (happy, angry, sad, etc.)")
        print("  - Save as .wav or .mp3 in test_media/audio/")

    # Show RAVDESS info
    download_ravdess_samples()

    # Create info file
    create_sample_info()

    print("\n" + "=" * 60)
    print("Audio files will be saved to:", AUDIO_DIR)
    print("=" * 60)
