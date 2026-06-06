"""
Diagram sub-agent.

Flow:
  1. Classify diagram type (sequence / flowchart / system / ER)
  2. Prompt LLM for JSON schema {nodes, edges}
  3. Validate JSON with Pydantic — retry if invalid
  4. Deterministic converter → draw.io XML
  5. Save .drawio file and return path
"""

import json
import re
import uuid
from pathlib import Path
from typing import Optional

import ollama
from pydantic import BaseModel, ValidationError

from config import REASON_MODEL, MAX_RETRIES, OUTPUTS_DIR


# ── Pydantic schemas ─────────────────────────────────────────────────────────

class Node(BaseModel):
    id: str
    label: str
    type: str = "default"   # gateway | service | database | queue | default
    x: Optional[int] = None
    y: Optional[int] = None

class Edge(BaseModel):
    source: str
    target: str
    label: str = ""

class DiagramSchema(BaseModel):
    title: str
    nodes: list[Node]
    edges: list[Edge]


# ── Type → draw.io style mapping ─────────────────────────────────────────────

NODE_STYLES = {
    "gateway":  "rounded=1;whiteSpace=wrap;fillColor=#dae8fc;strokeColor=#6c8ebf;",
    "service":  "rounded=1;whiteSpace=wrap;fillColor=#d5e8d4;strokeColor=#82b366;",
    "database": "shape=cylinder3;whiteSpace=wrap;fillColor=#fff2cc;strokeColor=#d6b656;",
    "queue":    "shape=mxgraph.cisco.servers.standard_server;fillColor=#f8cecc;strokeColor=#b85450;",
    "default":  "rounded=1;whiteSpace=wrap;",
}


class DiagramAgent:

    JSON_SYSTEM = """You are a system design expert.
The user will describe a system or architecture.
Respond ONLY with a valid JSON object — no markdown, no explanation, no extra text.
The JSON must follow this exact shape:
{
  "title": "Short diagram title",
  "nodes": [
    {"id": "1", "label": "Component name", "type": "service|gateway|database|queue|default", "x": 100, "y": 50}
  ],
  "edges": [
    {"source": "1", "target": "2", "label": "optional edge label"}
  ]
}
Place nodes left-to-right or top-to-bottom. Use x/y coordinates (step 200px between nodes).
Types: gateway, service, database, queue, default.
"""

    def __init__(self):
        pass

    async def run(self, task: str, history: list[dict]) -> str:
        diagram_type = self._classify_type(task)
        print(f"  [diagram_agent] type={diagram_type}")

        messages = [
            {"role": "system", "content": self.JSON_SYSTEM},
            {"role": "user",   "content": f"Create a {diagram_type} diagram for: {task}"},
        ]

        schema: DiagramSchema | None = None
        last_error = ""

        for attempt in range(1, MAX_RETRIES + 1):
            print(f"  [diagram_agent] LLM call attempt {attempt}/{MAX_RETRIES}")

            if attempt > 1:
                messages.append({
                    "role": "user",
                    "content": (
                        f"Your previous JSON was invalid: {last_error}\n"
                        "Return only corrected JSON, nothing else."
                    ),
                })

            response = ollama.chat(
                model=REASON_MODEL,
                messages=messages,
                options={"temperature": 0},
            )
            raw = response["message"]["content"].strip()
            messages.append({"role": "assistant", "content": raw})

            try:
                schema = self._parse_schema(raw)
                break
            except (json.JSONDecodeError, ValidationError) as e:
                last_error = str(e)
                print(f"  [diagram_agent] invalid JSON: {e}")

        if schema is None:
            return f"❌ Could not generate a valid diagram schema after {MAX_RETRIES} attempts."

        # Convert → save
        xml = self._to_drawio_xml(schema)
        out_path = OUTPUTS_DIR / f"{schema.title.replace(' ', '_')}_{uuid.uuid4().hex[:6]}.drawio"
        out_path.write_text(xml, encoding="utf-8")

        print(f"  [diagram_agent] saved → {out_path}")
        return (
            f"✅ Diagram generated: **{schema.title}**\n\n"
            f"Saved to: `{out_path}`\n\n"
            f"Open it in [draw.io](https://app.diagrams.net) or VS Code with the draw.io extension.\n\n"
            f"**Components:** {', '.join(n.label for n in schema.nodes)}\n"
            f"**Connections:** {len(schema.edges)}"
        )

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _classify_type(self, task: str) -> str:
        t = task.lower()
        if any(k in t for k in ["sequence", "flow", "step", "process"]):
            return "flowchart"
        if any(k in t for k in ["er ", "entity", "database schema", "erd"]):
            return "ER"
        if any(k in t for k in ["system", "architecture", "microservice", "infra"]):
            return "system"
        return "system"

    def _parse_schema(self, raw: str) -> DiagramSchema:
        # Strip markdown fences
        clean = re.sub(r"^```(?:json)?\n?", "", raw.strip())
        clean = re.sub(r"\n?```$", "", clean.strip())
        data = json.loads(clean)
        return DiagramSchema(**data)

    def _to_drawio_xml(self, schema: DiagramSchema) -> str:
        """Deterministic JSON → draw.io XML converter."""
        cells = []
        cells.append('    <mxCell id="0"/>')
        cells.append('    <mxCell id="1" parent="0"/>')

        # Auto-layout if coordinates not provided
        for i, node in enumerate(schema.nodes):
            x = node.x if node.x is not None else (i % 4) * 220 + 40
            y = node.y if node.y is not None else (i // 4) * 160 + 40
            style = NODE_STYLES.get(node.type, NODE_STYLES["default"])
            label = node.label.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            cells.append(
                f'    <mxCell id="{node.id}" value="{label}" style="{style}" '
                f'vertex="1" parent="1">'
                f'<mxGeometry x="{x}" y="{y}" width="160" height="60" as="geometry"/>'
                f'</mxCell>'
            )

        for i, edge in enumerate(schema.edges):
            label = edge.label.replace("&", "&amp;")
            cells.append(
                f'    <mxCell id="e{i}" value="{label}" style="edgeStyle=orthogonalEdgeStyle;" '
                f'edge="1" source="{edge.source}" target="{edge.target}" parent="1">'
                f'<mxGeometry relative="1" as="geometry"/>'
                f'</mxCell>'
            )

        inner = "\n".join(cells)
        return f"""<?xml version="1.0" encoding="UTF-8"?>
<mxfile host="copilot" version="21.0.0">
  <diagram name="{schema.title}">
    <mxGraphModel dx="1422" dy="762" grid="1" gridSize="10" guides="1"
                  tooltips="1" connect="1" arrows="1" fold="1"
                  page="1" pageScale="1" pageWidth="1169" pageHeight="827"
                  math="0" shadow="0">
      <root>
{inner}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
"""
