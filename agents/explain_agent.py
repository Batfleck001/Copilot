"""
Explain sub-agent — docs lookup + plain-language explanation.
"""

import ollama
from config import CODE_MODEL
from rag.dynamic_rag import DynamicRAG
from tools.framework_detector import detect_framework
from tools.cheatsheet_loader import load_cheatsheet


class ExplainAgent:

    SYSTEM_PROMPT = """You are a patient, expert technical teacher.
Explain concepts clearly with examples. Use the documentation context provided.
Format your answer with clear sections. Include short code snippets where helpful.
"""

    def __init__(self):
        self.rag = DynamicRAG()

    async def run(self, task: str, history: list[dict]) -> str:
        framework = detect_framework(task)
        print(f"  [explain_agent] framework={framework}")

        chunks: list[str] = []
        if framework:
            chunks = await self.rag.get_chunks(framework, task)

        cheatsheet = load_cheatsheet(framework) if framework else ""

        context_parts = []
        if cheatsheet:
            context_parts.append(f"## Cheatsheet: {framework}\n{cheatsheet}")
        if chunks:
            context_parts.append("## Documentation context\n" + "\n\n---\n\n".join(chunks))

        system = self.SYSTEM_PROMPT
        if context_parts:
            system += "\n\n" + "\n\n".join(context_parts)

        messages = [{"role": "system", "content": system}]
        for msg in history[-4:-1]:
            messages.append(msg)
        messages.append({"role": "user", "content": task})

        response = ollama.chat(
            model=CODE_MODEL,
            messages=messages,
            options={"temperature": 0.3},
        )
        return response["message"]["content"]
