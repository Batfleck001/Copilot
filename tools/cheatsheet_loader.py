"""
Cheatsheet loader — reads hand-curated markdown files from /cheatsheets/.
These are injected into every prompt for the relevant framework.
"""

from pathlib import Path
from config import CHEATSHEETS_DIR


def load_cheatsheet(framework: str | None) -> str:
    if not framework:
        return ""
    path = CHEATSHEETS_DIR / f"{framework}.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""
