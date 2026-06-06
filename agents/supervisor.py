"""
Supervisor agent — classifies intent and dispatches to sub-agents.
Owns conversation memory.
"""

import json
from pathlib import Path

import ollama

from config import CODE_MODEL, REASON_MODEL
from agents.code_agent import CodeAgent
from agents.diagram_agent import DiagramAgent
from agents.explain_agent import ExplainAgent


class SupervisorAgent:
    INTENT_PROMPT = """You are an intent classifier for a coding copilot.
Classify the user message into exactly one of these intents:
  code      — user wants code written, fixed, or refactored
  diagram   — user wants a system design diagram or architecture
  explain   — user wants an explanation, summary, or docs lookup
  clarify   — the request is ambiguous; we need more info

Respond with ONLY a JSON object, nothing else:
{"intent": "<code|diagram|explain|clarify>", "reason": "<one sentence>"}
"""

    def __init__(self):
        self.history: list[dict] = []
        self.code_agent    = CodeAgent()
        self.diagram_agent = DiagramAgent()
        self.explain_agent = ExplainAgent()

    def reset(self):
        self.history.clear()

    # ── Public entry point ───────────────────────────────────────────────────

    async def run(self, user_message: str) -> str:
        self.history.append({"role": "user", "content": user_message})

        intent = self._classify_intent(user_message)
        print(f"  [supervisor] intent={intent}")

        if intent == "code":
            result = await self.code_agent.run(user_message, self.history)
        elif intent == "diagram":
            result = await self.diagram_agent.run(user_message, self.history)
        elif intent == "explain":
            result = await self.explain_agent.run(user_message, self.history)
        else:
            result = self._clarify(user_message)

        self.history.append({"role": "assistant", "content": result})
        return result

    # ── Intent classification ────────────────────────────────────────────────

    def _classify_intent(self, message: str) -> str:
        try:
            response = ollama.chat(
                model=CODE_MODEL,
                messages=[
                    {"role": "system", "content": self.INTENT_PROMPT},
                    {"role": "user",   "content": message},
                ],
                options={"temperature": 0},
            )
            raw = response["message"]["content"].strip()
            # Strip markdown fences if present
            raw = raw.removeprefix("```json").removesuffix("```").strip()
            data = json.loads(raw)
            return data.get("intent", "explain")
        except Exception as e:
            print(f"  [supervisor] intent classification failed: {e}")
            return "explain"

    def _clarify(self, message: str) -> str:
        return (
            "I'm not sure what you need. Could you clarify — "
            "are you looking for code, a diagram, or an explanation?"
        )
