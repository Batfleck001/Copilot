"""
Web search using DuckDuckGo — no API key required.
Install: pip install duckduckgo-search
"""


def web_search(query: str, max_results: int = 8) -> list[dict]:
    """
    Returns list of dicts with keys: title, href, body.
    Falls back to empty list on error.
    """
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=max_results))
    except ImportError:
        print("  [web_search] duckduckgo-search not installed. Run: pip install duckduckgo-search")
        return []
    except Exception as e:
        print(f"  [web_search] error: {e}")
        return []
