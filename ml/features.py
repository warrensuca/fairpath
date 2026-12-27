"""
FairPath — Language Resource Tiers (Joshi et al., ACL 2020) & Structural Feature Extraction.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

# Joshi et al. (ACL 2020), "The State and Fate of Linguistic Diversity and Inclusion in the NLP World"
# Ordinal resource tiers 0 (Left-Behinds) through 5 (The Winners) from lang2tax.txt
JOSHI_LANGUAGE_TIERS: dict[str, int] = {
    # Tier 5: The Winners
    "en": 5, "es": 5, "zh": 5, "de": 5, "fr": 5, "ja": 5, "ar": 5,
    # Tier 4: The Underdogs
    "ru": 4, "hi": 4, "pt": 4, "ko": 4, "it": 4, "nl": 4, "pl": 4,
    "tr": 4, "vi": 4, "sv": 4, "cs": 4, "fi": 4, "hu": 4, "ca": 4,
    "fa": 4, "he": 4, "uk": 4, "el": 4, "ro": 4, "da": 4, "no": 4,
    # Tier 3: The Rising Stars
    "bn": 3, "th": 3, "id": 3, "ms": 3, "ta": 3, "ur": 3, "bg": 3,
    "hr": 3, "sr": 3, "sk": 3, "sl": 3, "lt": 3, "lv": 3, "et": 3,
    "tl": 3, "af": 3, "eu": 3, "gl": 3, "ka": 3,
    # Tier 2: The Hopefuls
    "sw": 2, "mr": 2, "kn": 2, "ml": 2, "gu": 2, "pa": 2, "ne": 2,
    "si": 2, "my": 2, "km": 2, "am": 2, "yo": 2, "ig": 2, "ha": 2,
    "zu": 2, "xh": 2, "kk": 2, "uz": 2, "az": 2, "hy": 2,
    # Tier 1: The Scraping-Bys
    "te": 1, "or": 1, "as": 1, "lo": 1, "mn": 1, "ky": 1, "tg": 1,
    "so": 1, "rw": 1, "sn": 1, "mg": 1, "ht": 1, "qu": 1, "gn": 1,
    # Tier 0: The Left-Behinds (default fallback for unmapped low-resource languages)
}

ISO_TO_SCRIPT: dict[str, str] = {
    "en": "Latin", "es": "Latin", "fr": "Latin", "de": "Latin", "pt": "Latin",
    "it": "Latin", "nl": "Latin", "pl": "Latin", "tr": "Latin", "vi": "Latin",
    "sw": "Latin", "id": "Latin", "ms": "Latin", "tl": "Latin", "yo": "Latin",
    "ha": "Latin", "zu": "Latin", "so": "Latin",
    "zh": "Han", "ja": "Japanese", "ko": "Hangul",
    "ru": "Cyrillic", "uk": "Cyrillic", "bg": "Cyrillic", "sr": "Cyrillic", "kk": "Cyrillic",
    "ar": "Arabic", "fa": "Arabic", "ur": "Arabic",
    "he": "Hebrew", "el": "Greek",
    "hi": "Devanagari", "mr": "Devanagari", "ne": "Devanagari",
    "bn": "Bengali", "as": "Bengali",
    "te": "Telugu", "ta": "Tamil", "kn": "Kannada", "ml": "Malayalam",
    "gu": "Gujarati", "pa": "Gurmukhi", "or": "Oriya", "si": "Sinhala",
    "th": "Thai", "lo": "Lao", "my": "Myanmar", "km": "Khmer",
    "am": "Ethiopic", "ka": "Georgian", "hy": "Armenian",
}

FEATURE_COLS: list[str] = [
    "language_tier",
    "script",
    "question_length",
    "sentence_count",
    "task_type",
    "latex_density",
    "math_symbol_density",
    "number_density",
    "code_density",
]

CATEGORICAL_FEATURES: list[str] = ["script", "task_type"]
NUMERIC_FEATURES: list[str] = [
    "language_tier",
    "question_length",
    "sentence_count",
    "latex_density",
    "math_symbol_density",
    "number_density",
    "code_density",
]

# Precompiled regexes for structural density features
_LATEX_RE = re.compile(
    r"\$\$[\s\S]*?\$\$|\$[^$\n]+\$|\\[a-zA-Z]+(?:\{[^}]*\})*|\\\(|\\\)|\\\[|\\\]"
)
_MATH_SYMBOL_RE = re.compile(r"[+\-*/=<>^%±×÷≤≥≠≈∑∫√∞πθλμσΔ∂∀∃∈∉⊂⊃∪∩]")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?。？！।]+(?:\s+|$)|\n+")
_CODE_TOKEN_RE = re.compile(
    r"```[\s\S]*?```|`[^`\n]+`|\b(?:def|class|return|import|from|for|while|if|elif|else|void|int|float|bool|null|None|True|False|printf|console\.log)\b|==|!=|<=|>=|->|=>|::|&&|\|\||[{}\[\];]"
)


def normalize_iso(language: str) -> str:
    if not language:
        return "en"
    code = language.strip().lower().replace("_", "-")
    if code.startswith("zh"):
        return "zh"
    return code.split("-")[0]


def get_language_tier(language: str, default_tier: int = 0) -> int:
    """Return Joshi et al. (2020) ordinal resource tier (0-5) for an ISO language code."""
    return JOSHI_LANGUAGE_TIERS.get(normalize_iso(language), default_tier)


def detect_script(language: str, text: str = "") -> str:
    """Map ISO code to writing script, falling back to Unicode script inspection for unseen languages."""
    iso = normalize_iso(language)
    if iso in ISO_TO_SCRIPT:
        return ISO_TO_SCRIPT[iso]

    counts: dict[str, int] = {}
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            script = name.split(" ")[0].title() if name else "Other"
            counts[script] = counts.get(script, 0) + 1
    if counts:
        return max(counts, key=counts.get)
    return "Other"


def extract_features(question: str, language: str, task_type: str = "other") -> dict[str, Any]:
    """Extract all 9 FairPath structural & language-tier features from a raw prompt."""
    text = question if isinstance(question, str) else ""
    length = len(text)
    denom = max(length, 1)

    # Sentence count (handles ASCII, CJK, Bengali danda '।', and newlines)
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(text) if p.strip()]
    sentence_count = max(1, len(parts)) if length > 0 else 0

    # LaTeX density: proportion of characters covered by LaTeX markup/commands
    latex_chars = sum(m.end() - m.start() for m in _LATEX_RE.finditer(text))
    latex_density = min(1.0, latex_chars / denom)

    # Math symbol density: proportion of mathematical operator/symbol characters
    math_chars = len(_MATH_SYMBOL_RE.findall(text))
    math_symbol_density = min(1.0, math_chars / denom)

    # Number density: proportion of numeric characters (including Unicode digits like ০-৯, ౦-౯, ๐-๙)
    num_chars = sum(1 for ch in text if ch.isdigit())
    number_density = min(1.0, num_chars / denom)

    # Code density: proportion of characters covered by code syntax/tokens
    code_chars = sum(m.end() - m.start() for m in _CODE_TOKEN_RE.finditer(text))
    code_density = min(1.0, code_chars / denom)

    return {
        "language_tier": get_language_tier(language),
        "script": detect_script(language, text),
        "question_length": length,
        "sentence_count": sentence_count,
        "task_type": str(task_type or "other").strip().lower(),
        "latex_density": round(latex_density, 6),
        "math_symbol_density": round(math_symbol_density, 6),
        "number_density": round(number_density, 6),
        "code_density": round(code_density, 6),
    }
