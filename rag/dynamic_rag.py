"""
DynamicRAG — self-building, per-framework vector store manager.

On first request for a framework:
  1. Resolve docs URL (known hint or web search)
  2. Crawl docs pages
  3. Chunk + embed with nomic-embed-text
  4. Persist to ChromaDB collection  fw_<framework>
  5. Update registry.json

All subsequent requests: instant retrieval from existing collection.
"""

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path

import chromadb
import ollama

from config import (
    CHROMA_DIR,
    REGISTRY_PATH,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    MAX_CRAWL_PAGES,
    KNOWN_DOC_URLS,
)
from rag.crawler import crawl_docs
from rag.chunker import chunk_text
from tools.web_search import web_search


class DynamicRAG:

    def __init__(self):
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # ── Public API ───────────────────────────────────────────────────────────

    async def get_chunks(self, framework: str, query: str) -> list[str]:
        """Return top-k relevant chunks. Auto-builds store if not cached."""
        registry = self._load_registry()

        if framework in registry:
            print(f"  [rag] cache hit for '{framework}'")
            collection = self.client.get_collection(registry[framework]["collection"])
        else:
            print(f"  [rag] cache miss — building store for '{framework}'")
            collection = await self._build_store(framework, registry)
            if collection is None:
                print(f"  [rag] failed to build store for '{framework}'")
                return []

        return self._retrieve(collection, query)

    async def refresh(self, framework: str):
        """Force-rebuild a framework's vector store."""
        registry = self._load_registry()
        if framework in registry:
            col_name = registry[framework]["collection"]
            try:
                self.client.delete_collection(col_name)
            except Exception:
                pass
            del registry[framework]
            self._save_registry(registry)
        await self.get_chunks(framework, "")

    def list_cached(self) -> list[str]:
        """Return list of frameworks with existing stores."""
        return list(self._load_registry().keys())

    # ── Build pipeline ───────────────────────────────────────────────────────

    async def _build_store(self, framework: str, registry: dict):
        # 1. Resolve URL
        docs_url = KNOWN_DOC_URLS.get(framework) or self._find_docs_url(framework)
        if not docs_url:
            return None
        print(f"  [rag] docs URL: {docs_url}")

        # 2. Crawl
        print(f"  [rag] crawling (max {MAX_CRAWL_PAGES} pages)...")
        pages = await crawl_docs(docs_url, max_pages=MAX_CRAWL_PAGES)
        print(f"  [rag] crawled {len(pages)} pages")
        if not pages:
            return None

        # 3. Chunk
        all_chunks: list[str] = []
        for page in pages:
            all_chunks.extend(chunk_text(page, CHUNK_SIZE, CHUNK_OVERLAP))
        print(f"  [rag] {len(all_chunks)} chunks created")

        # 4. Embed + persist
        col_name = f"fw_{framework}"
        try:
            self.client.delete_collection(col_name)
        except Exception:
            pass

        collection = self.client.create_collection(
            name=col_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Batch embed (Ollama handles one at a time — we batch for progress)
        BATCH = 50
        ids, docs, embeddings = [], [], []

        for i, chunk in enumerate(all_chunks):
            try:
                emb = ollama.embeddings(model=EMBED_MODEL, prompt=chunk)["embedding"]
            except Exception as e:
                print(f"  [rag] embed error on chunk {i}: {e}")
                continue

            ids.append(str(i))
            docs.append(chunk)
            embeddings.append(emb)

            if len(ids) >= BATCH:
                collection.add(ids=ids, documents=docs, embeddings=embeddings)
                ids, docs, embeddings = [], [], []
                print(f"  [rag] embedded {i+1}/{len(all_chunks)} chunks...", end="\r")

        if ids:
            collection.add(ids=ids, documents=docs, embeddings=embeddings)

        print(f"\n  [rag] persisted {collection.count()} chunks to '{col_name}'")

        # 5. Update registry
        registry[framework] = {
            "collection": col_name,
            "source_url":  docs_url,
            "built_at":    datetime.utcnow().isoformat(),
            "doc_count":   collection.count(),
        }
        self._save_registry(registry)

        return collection

    # ── Retrieval ────────────────────────────────────────────────────────────

    def _retrieve(self, collection, query: str) -> list[str]:
        if collection.count() == 0:
            return []
        try:
            q_emb = ollama.embeddings(model=EMBED_MODEL, prompt=query)["embedding"]
            results = collection.query(
                query_embeddings=[q_emb],
                n_results=min(TOP_K, collection.count()),
            )
            return results["documents"][0]
        except Exception as e:
            print(f"  [rag] retrieval error: {e}")
            return []

    # ── URL resolver ─────────────────────────────────────────────────────────

    def _find_docs_url(self, framework: str) -> str | None:
        print(f"  [rag] searching web for '{framework}' docs...")
        results = web_search(f"{framework} official documentation site:docs OR site:github")
        for r in results:
            url = r.get("href", "")
            if any(kw in url for kw in ["docs.", "/docs", "documentation", "readthedocs"]):
                return url
        return results[0].get("href") if results else None

    # ── Registry helpers ─────────────────────────────────────────────────────

    def _load_registry(self) -> dict:
        if REGISTRY_PATH.exists():
            return json.loads(REGISTRY_PATH.read_text())
        return {}

    def _save_registry(self, registry: dict):
        REGISTRY_PATH.write_text(json.dumps(registry, indent=2))
