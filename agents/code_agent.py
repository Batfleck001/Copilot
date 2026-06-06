"""
Code sub-agent.

Flow:
  1. Detect framework in query
  2. Pull RAG chunks (auto-builds vector store if needed)
  3. Load cheatsheet if available
  4. Build prompt → call LLM
  5. Extract code block
  6. Execute in sandbox → retry on error (max MAX_RETRIES)
  7. Return result
"""

import re
import subprocess
import tempfile
from pathlib import Path

import ollama

from config import CODE_MODEL, MAX_RETRIES
from rag.dynamic_rag import DynamicRAG
from tools.framework_detector import detect_framework
from tools.cheatsheet_loader import load_cheatsheet


class CodeAgent:
    SYSTEM_PROMPT = """You are an expert software engineer and coding assistant.
You have access to up-to-date framework documentation provided in the context below.
Always write clean, production-ready code with type hints and docstrings.
When you include code, wrap it in a single ```python ... ``` block.
After the code block, briefly explain what it does and any important usage notes.
"""

    def __init__(self):
        self.rag = DynamicRAG()

    async def run(self, task: str, history: list[dict]) -> str:
        framework = detect_framework(task)
        print(f"  [code_agent] framework={framework}")

        # 1. RAG retrieval (auto-builds if missing)
        chunks: list[str] = []
        if framework:
            print(f"  [code_agent] fetching RAG chunks for '{framework}'...")
            chunks = await self.rag.get_chunks(framework, task)

        # 2. Cheatsheet injection
        cheatsheet = load_cheatsheet(framework) if framework else ""

        # 3. Build prompt
        context_parts = []
        if cheatsheet:
            context_parts.append(f"## Framework cheatsheet: {framework}\n{cheatsheet}")
        if chunks:
            joined = "\n\n---\n\n".join(chunks)
            context_parts.append(f"## Relevant documentation\n{joined}")

        context_block = "\n\n".join(context_parts)

        messages = self._build_messages(task, context_block, history)

        # 4. Self-correction loop
        last_error = ""
        for attempt in range(1, MAX_RETRIES + 1):
            print(f"  [code_agent] LLM call attempt {attempt}/{MAX_RETRIES}")

            if attempt > 1 and last_error:
                messages.append({
                    "role": "user",
                    "content": (
                        f"The code you generated produced this error:\n```\n{last_error}\n```\n"
                        "Please fix it. Return the corrected code in a ```python block."
                    ),
                })

            response = ollama.chat(
                model=CODE_MODEL,
                messages=messages,
                options={"temperature": 0.2},
            )
            reply = response["message"]["content"]
            messages.append({"role": "assistant", "content": reply})

            # 5. Extract + execute
            code = self._extract_code(reply)
            if not code:
                return reply  # No code block — LLM gave prose answer

            error = self._run_code(code)
            if error is None:
                print(f"  [code_agent] execution OK on attempt {attempt}")
                return reply
            else:
                last_error = error
                print(f"  [code_agent] execution error:\n{error}")

        # All retries exhausted
        return (
            reply
            + f"\n\n⚠️  Note: execution produced an error after {MAX_RETRIES} attempts:\n"
            + f"```\n{last_error}\n```"
        )

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _build_messages(
        self, task: str, context: str, history: list[dict]
    ) -> list[dict]:
        system = self.SYSTEM_PROMPT
        if context:
            system += f"\n\n{context}"

        messages = [{"role": "system", "content": system}]
        # Include last 6 turns of history for context (not the current message)
        for msg in history[-6:-1]:
            messages.append(msg)
        messages.append({"role": "user", "content": task})
        return messages

    def _extract_code(self, text: str) -> str | None:
        match = re.search(r"```(?:python)?\n(.*?)```", text, re.DOTALL)
        return match.group(1).strip() if match else None

    def _run_code(self, code: str) -> str | None:
        """
        Run code in a temp file. Returns None on success, error string on failure.
        For production, replace with Docker sandbox.
        """
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(code)
            tmp_path = f.name

        try:
            result = subprocess.run(
                ["python", tmp_path],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if result.returncode != 0:
                return result.stderr.strip() or result.stdout.strip()
            return None
        except subprocess.TimeoutExpired:
            return "Execution timed out after 15 seconds."
        except Exception as e:
            return str(e)
        finally:
            Path(tmp_path).unlink(missing_ok=True)
