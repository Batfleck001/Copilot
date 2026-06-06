"""
Framework detector — keyword-based, no LLM needed.
Returns a framework_id string or None.
"""

from config import FRAMEWORK_KEYWORDS


def detect_framework(text: str) -> str | None:
    """
    Scan text for framework keywords.
    Returns the first matched framework_id, or None.
    """
    lowered = text.lower()
    for framework, keywords in FRAMEWORK_KEYWORDS.items():
        if any(kw.lower() in lowered for kw in keywords):
            return framework
    return None
