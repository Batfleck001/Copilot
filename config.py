"""
Central config. Edit model names and paths here.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).parent
STORES_DIR      = BASE_DIR / "stores"
CHROMA_DIR      = STORES_DIR / "chroma"
REGISTRY_PATH   = STORES_DIR / "registry.json"
CHEATSHEETS_DIR = BASE_DIR / "cheatsheets"
OUTPUTS_DIR     = BASE_DIR / "outputs"

for _d in [STORES_DIR, CHROMA_DIR, OUTPUTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ── Models ───────────────────────────────────────────────────────────────────
CODE_MODEL      = "qwen3:8b"   # swap to :7b for speed
REASON_MODEL    = "deepseek-r1:14b"     # used for system design
EMBED_MODEL     = "nomic-embed-text"    # local embeddings via Ollama

# ── RAG settings ─────────────────────────────────────────────────────────────
CHUNK_SIZE      = 512
CHUNK_OVERLAP   = 64
TOP_K           = 5
MAX_CRAWL_PAGES = 80

# ── Self-correction ──────────────────────────────────────────────────────────
MAX_RETRIES     = 3

# ── Framework keyword registry ───────────────────────────────────────────────
# key = framework_id, value = list of trigger keywords
FRAMEWORK_KEYWORDS: dict[str, list[str]] = {
    "langgraph":   ["langgraph", "stategraph", "add_node", "add_edge", "langgraph agent"],
    "nextjs":      ["next.js", "nextjs", "app router", "server actions", "use cache", "next/navigation"],
    "langchain":   ["langchain", "llmchain", "prompttemplate", "runnablepassthrough"],
    "fastapi":     ["fastapi", "apirouter", "depends", "httpexception"],
    "pydantic":    ["pydantic", "basemodel", "field validator", "model_validator"],
    "sqlalchemy":  ["sqlalchemy", "sessionmaker", "declarative_base", "alembic"],
    "pytorch":     ["pytorch", "torch.nn", "dataloader", "optim.adam"],
    "huggingface": ["huggingface", "transformers", "pipeline(", "autotokenizer"],
}

# ── Doc URL hints (optional — speeds up URL resolver) ────────────────────────
KNOWN_DOC_URLS: dict[str, str] = {
    "langgraph":   "https://langchain-ai.github.io/langgraph/",
    "nextjs":      "https://nextjs.org/docs",
    "langchain":   "https://python.langchain.com/docs/introduction/",
    "fastapi":     "https://fastapi.tiangolo.com/",
    "pydantic":    "https://docs.pydantic.dev/latest/",
    "sqlalchemy":  "https://docs.sqlalchemy.org/en/20/",
    "pytorch":     "https://pytorch.org/docs/stable/index.html",
    "huggingface": "https://huggingface.co/docs/transformers/index",
}
