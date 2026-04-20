"""Text cleaning for TF-IDF."""

from __future__ import annotations

import re
import unicodedata


def clean_text(text: str) -> str:
    """Lowercase, normalize unicode, collapse whitespace, strip."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)) # Normalize the text to Unicode Normalization Form (NFKC) to ensure consistent representation of characters.
    s = s.lower() # Convert the text to lowercase.
    s = re.sub(r"\s+", " ", s) # Replace multiple whitespace characters with a single space.
    return s.strip() # Remove leading and trailing whitespace.
