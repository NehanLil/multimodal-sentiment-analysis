"""
Text Normalizer for Social Media Text
======================================
This module provides rule-based text normalization for noisy social media text.
It handles:
  - Emoji conversion to descriptive text
  - Slang/abbreviation expansion
  - Repeated character reduction (e.g., "soooo" → "so")
  - Hashtag segmentation (e.g., #NeverGiveUp → "Never Give Up")
  - URL and mention placeholder replacement
  - Basic punctuation and whitespace cleanup

No machine learning is used here — all rules are handcrafted for explainability.
"""

import re
import json
import os
import emoji


# ---------------------------------------------------------------------------
# Load slang dictionary from JSON file
# ---------------------------------------------------------------------------
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
_SLANG_PATH = os.path.join(_DATA_DIR, "slang_dict.json")

with open(_SLANG_PATH, "r", encoding="utf-8") as f:
    SLANG_DICT: dict[str, str] = json.load(f)


# ---------------------------------------------------------------------------
# 1. Emoji → Text
# ---------------------------------------------------------------------------
def convert_emojis(text: str) -> str:
    """
    Replace emoji characters with their English text description.
    Example: "I love this 😂" → "I love this face with tears of joy"

    Uses the `emoji` library's demojize function, then strips the colons
    and replaces underscores with spaces for readability.
    """
    # emoji.demojize converts 😂 → :face_with_tears_of_joy:
    text = emoji.demojize(text, language="en")
    # Remove the surrounding colons and replace underscores with spaces
    # Pattern matches :emoji_name: and converts to "emoji name"
    text = re.sub(
        r":([a-zA-Z0-9_\-&']+?):",
        lambda m: " " + m.group(1).replace("_", " ").replace("-", " ") + " ",
        text,
    )
    return text.strip()


# ---------------------------------------------------------------------------
# 2. Slang / Abbreviation Expansion
# ---------------------------------------------------------------------------
def expand_slang(text: str) -> str:
    """
    Replace internet slang and abbreviations with full-form equivalents.
    Example: "brb gonna eat lol" → "be right back gonna eat laughing out loud"

    Uses word-boundary regex matching so partial words aren't replaced
    (e.g., "follow" won't be affected by the "f" → "..." mapping).

    Preserves trailing punctuation (e.g., "lol!" → "laughing out loud!")
    """
    words = text.split()
    expanded = []
    punctuation_chars = ".,!?;:'\""

    for word in words:
        # Separate leading/trailing punctuation from the core word
        leading_punct = ""
        trailing_punct = ""
        core = word

        # Extract leading punctuation
        while core and core[0] in punctuation_chars:
            leading_punct += core[0]
            core = core[1:]

        # Extract trailing punctuation
        while core and core[-1] in punctuation_chars:
            trailing_punct = core[-1] + trailing_punct
            core = core[:-1]

        # Check lowercase core against slang dictionary
        lower_core = core.lower()
        if lower_core in SLANG_DICT:
            # Replace with expanded form, preserve punctuation
            expanded.append(leading_punct + SLANG_DICT[lower_core] + trailing_punct)
        else:
            expanded.append(word)

    return " ".join(expanded)


# ---------------------------------------------------------------------------
# 3. Repeated Character Reduction
# ---------------------------------------------------------------------------
def reduce_repeated_chars(text: str) -> str:
    """
    Reduce sequences of 3+ identical characters to 2.
    Example: "soooo gooood" → "soo good"  (keeps max 2 for natural feel)
             "!!!!!!!"      → "!!"
             "hahahaha"     → "hahaha"  (repeating pair preserved)

    This handles the common social media pattern of elongating words
    for emphasis without destroying legitimate double letters (e.g., "good").
    """
    # Replace 3+ of the same character with just 2
    text = re.sub(r"(.)\1{2,}", r"\1\1", text)
    return text


# ---------------------------------------------------------------------------
# 4. Hashtag Segmentation
# ---------------------------------------------------------------------------
def segment_hashtags(text: str) -> str:
    """
    Split CamelCase hashtags into separate words.
    Example: "#NeverGiveUp" → "Never Give Up"
             "#love"        → "love"

    Uses a regex that inserts spaces before uppercase letters that follow
    lowercase letters (CamelCase splitting).
    """
    def split_hashtag(match):
        tag = match.group(1)
        # Insert space before each uppercase letter preceded by a lowercase letter
        segmented = re.sub(r"([a-z])([A-Z])", r"\1 \2", tag)
        # Also handle sequences of uppercase followed by lowercase: "HTMLParser" → "HTML Parser"
        segmented = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", segmented)
        return segmented

    # Match hashtags: # followed by word characters
    text = re.sub(r"#(\w+)", split_hashtag, text)
    return text


# ---------------------------------------------------------------------------
# 5. URL and Mention Replacement
# ---------------------------------------------------------------------------
def replace_urls(text: str) -> str:
    """Replace URLs with a placeholder token [URL]."""
    text = re.sub(r"http\S+|www\.\S+", "[URL]", text)
    return text


def replace_mentions(text: str) -> str:
    """Replace @mentions with a placeholder token [USER]."""
    text = re.sub(r"@\w+", "[USER]", text)
    return text


# ---------------------------------------------------------------------------
# 6. Context-Aware Profanity Normalization
# ---------------------------------------------------------------------------
# Profanity in social media is *highly* context-dependent (Pamungkas et al.,
# LREC 2020 — "Do You Really Want to Hurt Me?").  The same word can be:
#   - Positive:  "this shit fire"       → amazing
#   - Negative:  "this product is shit" → terrible
#   - Surprise:  "oh shit!"             → oh wow
#
# Strategy:
#   1. Match SPECIFIC positive patterns → replace with positive words
#   2. Match SPECIFIC negative patterns → replace with negative words
#   3. Match exclamatory patterns       → replace with surprise words
#   4. LEAVE AMBIGUOUS CASES ALONE      → the twitter-roberta model was
#      trained on 124M tweets and handles profanity-in-context far better
#      than any regex rules we could write.
#
# The patterns are applied in order — more specific patterns first.
# ---------------------------------------------------------------------------

_PROFANITY_PATTERNS = [
    # ── POSITIVE / EMPHATIC USES ──────────────────────────────────────────
    # "the shit" = slang for "the best"
    (r"\bthe\s+shit\b", "the best"),
    # "this/that shit" + optional positive word → positive emphasis
    (r"\b(this|that)\s+shit\b", r"\1 thing"),
    # "no cap" → truly
    (r"\bno\s+cap\b", "truly"),
    # "hell yeah" / "hell yes" → emphatic agreement
    (r"\bhell\s+(yeah|yes)\b", "absolutely yes"),
    # "as hell" → very much  ("funny as hell")
    (r"\bas\s+hell\b", "very much"),
    # "badass" → impressive
    (r"\bbadass\b", "impressive"),
    # "bitchin" → excellent
    (r"\bbitchin\b", "excellent"),

    # ── NEGATIVE USES ─────────────────────────────────────────────────────
    # "[noun] is shit/crap/trash/garbage" — genuinely negative
    (r"\bis\s+shit\b", "is terrible"),
    (r"\bis\s+crap\b", "is terrible"),
    (r"\bis\s+trash\b", "is terrible"),
    (r"\bis\s+garbage\b", "is terrible"),
    # "piece of shit/crap" — very negative
    (r"\bpiece\s+of\s+shit\b", "terrible thing"),
    (r"\bpiece\s+of\s+crap\b", "terrible thing"),
    # "like shit" — "feels like shit", "looks like shit"
    (r"\blike\s+shit\b", "terrible"),
    # "shitty" / "crappy" — always negative adjectives
    (r"\bshitty\b", "terrible"),
    (r"\bcrappy\b", "terrible"),
    # "shit [noun]" — negative modifier ("shit product", "shit quality")
    (r"\bshit\s+(product|service|quality|company|food|movie|show|game"
     r"|app|place|work|job|day|weather|luck|experience|idea|design)\b",
     r"terrible \1"),

    # ── EXCLAMATORY / SURPRISE ────────────────────────────────────────────
    # Include common misspellings: holey/holee/holyyy, ohh/ooh
    (r"\b(oh+|ooh|holy|holey|holee|holyyy*)\s+shit\b", "oh wow"),
    (r"\b(oh+|ooh|holy|holey|holee|holyyy*)\s+crap\b", "oh wow"),
    (r"\b(oh+|ooh|holy|holey|holee|holyyy*)\s+fuck\b", "oh wow"),
    (r"\bwhat\s+the\s+(hell|shit|fuck|crap)\b", "what on earth"),

    # ── EMPHASIS MODIFIERS ────────────────────────────────────────────────
    # "damn [positive_adj]" → "very [positive_adj]"
    (r"\bdamn\s+(good|nice|cool|right|straight|well|fine|sure|funny"
     r"|great|amazing|beautiful|tasty|fast|smart|impressive)\b",
     r"very \1"),
    # "damn [negative target]" → stays negative  ("damn this", "damn it")
    (r"\bdamn\s+(this|that|it|you|them|him|her)\b", r"curse \1"),

    # ── DEFAULT: NO blanket replacement ───────────────────────────────────
    # Remaining ambiguous "shit", "damn", "hell" etc. are LEFT AS-IS.
    # The twitter-roberta sentiment model (trained on 124M tweets) handles
    # profanity in context far better than naive find-and-replace.
]


def neutralize_profanity_slang(text: str) -> str:
    """
    Context-aware profanity normalization.

    Instead of blanket-replacing profanity (which destroys negative sentiment
    in phrases like "this product is shit"), this function only handles
    patterns where the intent is clear:
      - Positive slang:  "this shit fire" → "this thing fire"
      - Negative usage:  "is shit"        → "is terrible"
      - Exclamatory:     "oh shit"        → "oh wow"
      - Ambiguous:       left as-is for the ML model to interpret

    Examples:
      "this shit lit af"                     → "this thing lit af"
      "this product is shit"                 → "this product is terrible"
      "oh shit that's cool"                  → "oh wow that's cool"
      "I feel like shit"                     → "I feel terrible"
      "shit happens"                         → "shit happens"  (left alone)
    """
    for pattern, replacement in _PROFANITY_PATTERNS:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text


# ---------------------------------------------------------------------------
# 7. Whitespace and Punctuation Cleanup
# ---------------------------------------------------------------------------
def clean_whitespace(text: str) -> str:
    """Collapse multiple spaces into one and strip leading/trailing whitespace."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Master Normalization Function
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    """
    Apply the full normalization pipeline to a piece of social media text.

    Pipeline order:
      1. Replace URLs              → removes noise from links
      2. Replace @mentions         → removes user-specific noise
      3. Convert emojis            → turns emoji into readable text
      4. Segment hashtags          → breaks CamelCase tags into words
      5. Expand slang              → replaces abbreviations with full words
      6. Neutralize profanity slang → converts slang profanity to neutral words
      7. Reduce repeated chars     → normalizes elongated words
      8. Clean whitespace          → final cleanup

    Returns the cleaned, normalized text string.
    """
    text = replace_urls(text)
    text = replace_mentions(text)
    text = convert_emojis(text)
    text = segment_hashtags(text)
    text = expand_slang(text)
    text = neutralize_profanity_slang(text)
    text = reduce_repeated_chars(text)
    text = clean_whitespace(text)
    return text


# ---------------------------------------------------------------------------
# Quick test when run directly
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    samples = [
        "OMG 😂😂 this is sooo funny lol #BestDayEver @john",
        "smh cant believe this... brb 🙄🙄🙄 https://t.co/abc123",
        "ngl this movie was gr8 tbh 🔥🔥🔥 #NeverGiveUp",
        "idk what ur talking abt 😢😢 plz help me",
    ]
    for sample in samples:
        print(f"Original : {sample}")
        print(f"Normalized: {normalize_text(sample)}")
        print("-" * 60)
