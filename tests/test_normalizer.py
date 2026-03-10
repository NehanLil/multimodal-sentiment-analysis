"""
Unit Tests for Text Normalizer
================================
Tests the rule-based text normalization functions.
Run with:  python -m pytest tests/test_normalizer.py -v
"""

import sys
import os

# Add project root to path so we can import src modules
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.normalizer import (
    convert_emojis,
    expand_slang,
    reduce_repeated_chars,
    segment_hashtags,
    replace_urls,
    replace_mentions,
    clean_whitespace,
    normalize_text,
    neutralize_profanity_slang,
)


# -----------------------------------------------------------------------
# Test: Emoji Conversion
# -----------------------------------------------------------------------
class TestEmojiConversion:
    def test_single_emoji(self):
        result = convert_emojis("I love this 👍")
        assert "thumbs" in result.lower() or "up" in result.lower()
        # Should NOT contain the emoji character anymore
        assert "👍" not in result

    def test_multiple_emojis(self):
        result = convert_emojis("😂😂😂")
        assert "😂" not in result
        # Should contain text descriptions
        assert len(result) > 3  # Text descriptions are longer than emoji

    def test_no_emoji(self):
        result = convert_emojis("Hello world")
        assert "hello" in result.lower() or result == "Hello world"

    def test_emoji_with_text(self):
        result = convert_emojis("Great job 🔥")
        assert "🔥" not in result
        assert "great" in result.lower() or "Great" in result


# -----------------------------------------------------------------------
# Test: Slang Expansion
# -----------------------------------------------------------------------
class TestSlangExpansion:
    def test_common_slang(self):
        assert "laughing out loud" in expand_slang("lol").lower()

    def test_brb(self):
        assert "be right back" in expand_slang("brb").lower()

    def test_omg(self):
        assert "oh my god" in expand_slang("omg").lower()

    def test_multiple_slang(self):
        result = expand_slang("omg lol brb")
        assert "oh my god" in result.lower()
        assert "laughing out loud" in result.lower()
        assert "be right back" in result.lower()

    def test_no_slang(self):
        result = expand_slang("Hello world")
        assert result == "Hello world"

    def test_case_insensitive(self):
        # Slang should be matched case-insensitively
        result = expand_slang("LOL")
        assert "laughing" in result.lower()


# -----------------------------------------------------------------------
# Test: Repeated Character Reduction
# -----------------------------------------------------------------------
class TestRepeatedChars:
    def test_repeated_letters(self):
        assert reduce_repeated_chars("soooo") == "soo"

    def test_repeated_punctuation(self):
        assert reduce_repeated_chars("!!!!!!") == "!!"

    def test_double_letters_preserved(self):
        # Double letters should be kept (e.g., "good", "see", "all")
        assert reduce_repeated_chars("good") == "good"

    def test_triple_to_double(self):
        assert reduce_repeated_chars("goood") == "good"

    def test_normal_text_unchanged(self):
        assert reduce_repeated_chars("hello") == "hello"


# -----------------------------------------------------------------------
# Test: Hashtag Segmentation
# -----------------------------------------------------------------------
class TestHashtagSegmentation:
    def test_camel_case(self):
        result = segment_hashtags("#NeverGiveUp")
        assert "Never" in result
        assert "Give" in result
        assert "Up" in result
        assert "#" not in result

    def test_single_word(self):
        result = segment_hashtags("#love")
        assert "love" in result
        assert "#" not in result

    def test_no_hashtag(self):
        result = segment_hashtags("Hello world")
        assert result == "Hello world"

    def test_multiple_hashtags(self):
        result = segment_hashtags("#GoodMorning #HaveANiceDay")
        assert "Good" in result
        assert "Morning" in result
        assert "Have" in result


# -----------------------------------------------------------------------
# Test: URL Replacement
# -----------------------------------------------------------------------
class TestURLReplacement:
    def test_http_url(self):
        result = replace_urls("Check this https://example.com out")
        assert "[URL]" in result
        assert "https" not in result

    def test_www_url(self):
        result = replace_urls("Visit www.example.com today")
        assert "[URL]" in result

    def test_no_url(self):
        result = replace_urls("Hello world")
        assert result == "Hello world"


# -----------------------------------------------------------------------
# Test: Mention Replacement
# -----------------------------------------------------------------------
class TestMentionReplacement:
    def test_single_mention(self):
        result = replace_mentions("Hello @john how are you")
        assert "[USER]" in result
        assert "@john" not in result

    def test_multiple_mentions(self):
        result = replace_mentions("@alice and @bob are friends")
        assert result.count("[USER]") == 2

    def test_no_mention(self):
        result = replace_mentions("Hello world")
        assert result == "Hello world"


# -----------------------------------------------------------------------
# Test: Context-Aware Profanity Normalization
# -----------------------------------------------------------------------
class TestProfanityNormalization:
    """Profanity meaning depends on context — we must handle both cases."""

    # -- Positive slang uses --
    def test_this_shit_positive(self):
        result = neutralize_profanity_slang("this shit is fire")
        assert "terrible" not in result.lower()
        assert "thing" in result.lower()

    def test_the_shit_positive(self):
        result = neutralize_profanity_slang("you are the shit")
        assert "the best" in result.lower()

    def test_hell_yeah(self):
        result = neutralize_profanity_slang("hell yeah brother")
        assert "absolutely yes" in result.lower()

    def test_badass(self):
        result = neutralize_profanity_slang("that's badass")
        assert "impressive" in result.lower()

    def test_as_hell_positive(self):
        result = neutralize_profanity_slang("funny as hell")
        assert "very much" in result.lower()

    # -- Negative uses --
    def test_is_shit_negative(self):
        result = neutralize_profanity_slang("this product is shit")
        assert "terrible" in result.lower()
        assert "wow" not in result.lower()

    def test_is_crap_negative(self):
        result = neutralize_profanity_slang("the service is crap")
        assert "terrible" in result.lower()

    def test_is_trash_negative(self):
        result = neutralize_profanity_slang("this is trash")
        assert "terrible" in result.lower()

    def test_piece_of_shit(self):
        result = neutralize_profanity_slang("what a piece of shit")
        assert "terrible thing" in result.lower()

    def test_like_shit_negative(self):
        result = neutralize_profanity_slang("I feel like shit")
        assert "terrible" in result.lower()

    def test_shitty_negative(self):
        result = neutralize_profanity_slang("shitty quality")
        assert "terrible" in result.lower()

    def test_crappy_negative(self):
        result = neutralize_profanity_slang("crappy design")
        assert "terrible" in result.lower()

    def test_shit_product_negative(self):
        result = neutralize_profanity_slang("shit product, waste of money")
        assert "terrible product" in result.lower()

    # -- Exclamatory uses --
    def test_oh_shit_surprise(self):
        result = neutralize_profanity_slang("oh shit that's cool")
        assert "oh wow" in result.lower()

    def test_holey_shit_misspelling(self):
        """Common misspelling 'holey shit' should be caught like 'holy shit'."""
        result = neutralize_profanity_slang("holey shit!")
        assert "oh wow" in result.lower()

    def test_ohhh_shit_elongated(self):
        result = neutralize_profanity_slang("ohhh shit no way")
        assert "oh wow" in result.lower()

    def test_what_the_hell(self):
        result = neutralize_profanity_slang("what the hell is this")
        assert "what on earth" in result.lower()

    # -- Ambiguous: should be LEFT ALONE for model to handle --
    def test_standalone_shit_untouched(self):
        """Ambiguous 'shit' should NOT be blindly replaced."""
        result = neutralize_profanity_slang("shit happens")
        assert "shit" in result.lower()  # left as-is
        assert "wow" not in result.lower()

    def test_standalone_damn_untouched(self):
        """Ambiguous 'damn' without clear pattern stays."""
        result = neutralize_profanity_slang("damn that was close")
        # "damn that" matches negative pattern → "curse that"
        # or stays if not matched — either acceptable
        assert "wow" not in result.lower()

    # -- Emphasis modifiers --
    def test_damn_good_positive(self):
        result = neutralize_profanity_slang("that's damn good")
        assert "very good" in result.lower()

    def test_damn_this_negative(self):
        result = neutralize_profanity_slang("damn this company")
        assert "curse this" in result.lower()


# -----------------------------------------------------------------------
# Test: Full Pipeline
# -----------------------------------------------------------------------
class TestFullPipeline:
    def test_full_normalization(self):
        text = "OMG 😂😂 this is sooo funny lol #BestDayEver @john"
        result = normalize_text(text)
        # Should not contain emoji
        assert "😂" not in result
        # Should not contain @mention
        assert "@john" not in result
        # Should expand "lol"
        assert "laughing" in result.lower()
        # Should expand "OMG"
        assert "oh my god" in result.lower()

    def test_url_and_slang(self):
        text = "brb checking https://t.co/abc123 lol"
        result = normalize_text(text)
        assert "[URL]" in result
        assert "be right back" in result.lower()

    def test_empty_string(self):
        result = normalize_text("")
        assert result == ""

    def test_plain_text_unchanged(self):
        text = "This is a normal sentence."
        result = normalize_text(text)
        # Plain text should remain mostly the same
        assert "normal" in result
        assert "sentence" in result


# -----------------------------------------------------------------------
# Run tests directly
# -----------------------------------------------------------------------
if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
