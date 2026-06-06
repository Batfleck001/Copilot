"""
Recursive documentation crawler.
Uses crawl4ai for clean markdown extraction.
Falls back to requests + BeautifulSoup if crawl4ai unavailable.
"""

import asyncio
from urllib.parse import urljoin, urlparse


async def crawl_docs(start_url: str, max_pages: int = 80) -> list[str]:
    """Crawl docs site starting at start_url. Returns list of clean markdown strings."""
    try:
        return await _crawl_with_crawl4ai(start_url, max_pages)
    except ImportError:
        print("  [crawler] crawl4ai not found, falling back to requests")
        return await _crawl_with_requests(start_url, max_pages)


# ── Primary: crawl4ai ────────────────────────────────────────────────────────

async def _crawl_with_crawl4ai(start_url: str, max_pages: int) -> list[str]:
    from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
    from crawl4ai.content_filter_strategy import PruningContentFilter
    from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

    base_domain = urlparse(start_url).netloc
    visited: set[str] = set()
    queue: list[str] = [start_url]
    pages: list[str] = []

    # Config for clean markdown
    md_gen = DefaultMarkdownGenerator(
        content_filter=PruningContentFilter(threshold=0.48, threshold_type="fixed")
    )
    run_cfg = CrawlerRunConfig(markdown_generator=md_gen)

    async with AsyncWebCrawler(config=BrowserConfig(headless=True)) as crawler:
        while queue and len(pages) < max_pages:
            url = queue.pop(0)
            if url in visited:
                continue
            visited.add(url)

            try:
                result = await crawler.arun(url, config=run_cfg)
            except Exception as e:
                print(f"  [crawler] error on {url}: {e}")
                continue

            if not result.success:
                continue

            content = result.markdown_v2.fit_markdown if hasattr(result, "markdown_v2") else result.markdown
            if content and len(content) > 200:
                pages.append(content)

            # Queue same-domain links
            for link in (result.links or {}).get("internal", []):
                href = link if isinstance(link, str) else link.get("href", "")
                if not href:
                    continue
                full = urljoin(url, href).split("#")[0]  # strip anchors
                if urlparse(full).netloc == base_domain and full not in visited:
                    queue.append(full)

    return pages


# ── Fallback: requests + BeautifulSoup ───────────────────────────────────────

async def _crawl_with_requests(start_url: str, max_pages: int) -> list[str]:
    import requests
    from bs4 import BeautifulSoup

    base_domain = urlparse(start_url).netloc
    visited: set[str] = set()
    queue: list[str] = [start_url]
    pages: list[str] = []

    headers = {"User-Agent": "Mozilla/5.0 (copilot-rag-builder/1.0)"}

    def fetch(url: str) -> tuple[str, list[str]]:
        try:
            r = requests.get(url, headers=headers, timeout=10)
            r.raise_for_status()
        except Exception:
            return "", []

        soup = BeautifulSoup(r.text, "html.parser")

        # Remove nav, footer, sidebar
        for tag in soup(["nav", "footer", "aside", "script", "style"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        links = []
        for a in soup.find_all("a", href=True):
            href = urljoin(url, a["href"]).split("#")[0]
            if urlparse(href).netloc == base_domain:
                links.append(href)

        return text, links

    # Run in executor to avoid blocking event loop
    loop = asyncio.get_event_loop()
    while queue and len(pages) < max_pages:
        url = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)

        text, links = await loop.run_in_executor(None, fetch, url)
        if text and len(text) > 200:
            pages.append(text)
        for link in links:
            if link not in visited:
                queue.append(link)

    return pages
