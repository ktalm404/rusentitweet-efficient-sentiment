"""Conservative normalisation for short Russian social-media messages."""

from __future__ import annotations

import re

URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-zА-Яа-яЁё0-9_]+")
SPACE_RE = re.compile(r"\s+")


def normalize_tweet(text: str) -> str:
    """Normalise variable identifiers without deleting sentiment-bearing tokens.

    Hashtags, emoji, punctuation, case, and negation are intentionally retained. URLs
    and handles are replaced rather than removed so that their discourse role survives.
    """
    value = "" if text is None else str(text)
    value = URL_RE.sub(" __URL__ ", value)
    value = HANDLE_RE.sub(" __USER__ ", value)
    return SPACE_RE.sub(" ", value).strip()
