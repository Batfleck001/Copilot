"""
CLI utility for managing RAG vector stores.

Usage:
  python rag_manager.py list                     # show all cached frameworks
  python rag_manager.py build langgraph          # force-build a store
  python rag_manager.py refresh nextjs           # rebuild (delete + rebuild)
  python rag_manager.py delete fastapi           # delete a store
  python rag_manager.py status                   # registry details
"""

import asyncio
import sys
import json
from config import REGISTRY_PATH
from rag.dynamic_rag import DynamicRAG


rag = DynamicRAG()


def cmd_list():
    cached = rag.list_cached()
    if not cached:
        print("No frameworks cached yet.")
    else:
        print(f"Cached frameworks ({len(cached)}):")
        for fw in cached:
            print(f"  • {fw}")


def cmd_status():
    if not REGISTRY_PATH.exists():
        print("No registry found.")
        return
    registry = json.loads(REGISTRY_PATH.read_text())
    if not registry:
        print("Registry is empty.")
        return
    for fw, meta in registry.items():
        print(f"\n{fw}")
        print(f"  Collection : {meta['collection']}")
        print(f"  Source     : {meta['source_url']}")
        print(f"  Built at   : {meta['built_at']}")
        print(f"  Doc chunks : {meta['doc_count']}")


async def cmd_build(framework: str):
    print(f"Building vector store for '{framework}'...")
    chunks = await rag.get_chunks(framework, "test")
    print(f"Done. Retrieved {len(chunks)} sample chunks.")


async def cmd_refresh(framework: str):
    print(f"Refreshing vector store for '{framework}'...")
    await rag.refresh(framework)
    print("Done.")


def cmd_delete(framework: str):
    registry = rag._load_registry()
    if framework not in registry:
        print(f"'{framework}' not in registry.")
        return
    col_name = registry[framework]["collection"]
    try:
        rag.client.delete_collection(col_name)
    except Exception as e:
        print(f"Error deleting collection: {e}")
    del registry[framework]
    rag._save_registry(registry)
    print(f"Deleted '{framework}' from registry and ChromaDB.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] == "list":
        cmd_list()
    elif args[0] == "status":
        cmd_status()
    elif args[0] == "build" and len(args) == 2:
        asyncio.run(cmd_build(args[1]))
    elif args[0] == "refresh" and len(args) == 2:
        asyncio.run(cmd_refresh(args[1]))
    elif args[0] == "delete" and len(args) == 2:
        cmd_delete(args[1])
    else:
        print(__doc__)
