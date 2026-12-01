"""Ejecución de turnos con traza ReAct (pensar → actuar → observar → responder).

`run_turn` recorre el grafo con `astream(stream_mode="updates")` y registra cada
paso: qué decidió el agente, qué herramienta llamó, qué observó y qué respondió.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.errors import GraphRecursionError

from agente_pedidos import config
from agente_pedidos.graph import AgentGraph

type EventKind = Literal["usuario", "llamada_herramienta", "observacion", "respuesta", "limite_recursion"]


@dataclass(slots=True)
class TraceEvent:
    paso: int
    nodo: str
    tipo: EventKind
    contenido: Any
    herramienta: str | None = None
    error: bool = False


@dataclass(slots=True)
class TurnTrace:
    thread_id: str
    pregunta: str
    eventos: list[TraceEvent] = field(default_factory=list)
    respuesta: str = ""
    llamadas_herramientas: int = 0
    inicio: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse(content: str) -> Any:
    try:
        return json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return content


def _text(message: AIMessage) -> str:
    return message.text.strip() if isinstance(message.text, str) else str(message.content)


def thread_config(thread_id: str, recursion_limit: int = config.RECURSION_LIMIT) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}


async def run_turn(
    app: AgentGraph,
    thread_id: str,
    pregunta: str,
    recursion_limit: int = config.RECURSION_LIMIT,
) -> TurnTrace:
    """Ejecuta un turno del usuario en un thread y devuelve la traza completa."""
    trace = TurnTrace(thread_id=thread_id, pregunta=pregunta)
    trace.eventos.append(TraceEvent(0, "usuario", "usuario", pregunta))
    step = 0
    try:
        async for update in app.astream(
            {"messages": [HumanMessage(pregunta)]},
            thread_config(thread_id, recursion_limit),
            stream_mode="updates",
        ):
            for node, delta in update.items():
                if not isinstance(delta, dict):
                    continue
                for msg in delta.get("messages", []):
                    step += 1
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for call in msg.tool_calls:
                            trace.llamadas_herramientas += 1
                            trace.eventos.append(
                                TraceEvent(
                                    step,
                                    node,
                                    "llamada_herramienta",
                                    {"argumentos": call["args"], "razonamiento": _text(msg) or None},
                                    herramienta=call["name"],
                                )
                            )
                    elif isinstance(msg, AIMessage):
                        trace.respuesta = _text(msg)
                        trace.eventos.append(TraceEvent(step, node, "respuesta", trace.respuesta))
                    elif isinstance(msg, ToolMessage):
                        observed = _parse(msg.content if isinstance(msg.content, str) else str(msg.content))
                        is_error = msg.status == "error" or (isinstance(observed, dict) and "error" in observed)
                        trace.eventos.append(
                            TraceEvent(
                                step,
                                node,
                                "observacion",
                                observed,
                                herramienta=msg.name,
                                error=is_error,
                            )
                        )
    except GraphRecursionError:
        trace.respuesta = (
            f"Corté el razonamiento al llegar al límite de {recursion_limit} pasos sin una respuesta final."
        )
        trace.eventos.append(TraceEvent(step + 1, "grafo", "limite_recursion", trace.respuesta, error=True))
    return trace


def format_trace(trace: TurnTrace) -> str:
    """Formato de log legible, como el ejemplo de la consigna."""
    lines = [f'[thread={trace.thread_id}] Usuario: "{trace.pregunta}"']
    for ev in trace.eventos[1:]:
        if ev.tipo == "llamada_herramienta":
            args = ", ".join(f"{k}={v!r}" for k, v in ev.contenido["argumentos"].items())
            lines.append(f"  → [{ev.paso}] El agente decide usar la herramienta: {ev.herramienta}({args})")
        elif ev.tipo == "observacion":
            label = "devuelve un ERROR" if ev.error else "devuelve"
            lines.append(f"  → [{ev.paso}] La herramienta {label}: {json.dumps(ev.contenido, ensure_ascii=False)}")
        elif ev.tipo == "respuesta":
            lines.append(f"  → [{ev.paso}] El agente razona: ya tiene lo necesario → responde.")
        elif ev.tipo == "limite_recursion":
            lines.append(f"  → [{ev.paso}] Límite de recursión alcanzado.")
    lines.append(f'Respuesta: "{trace.respuesta}"')
    lines.append(f"(llamadas a herramientas en este turno: {trace.llamadas_herramientas})")
    return "\n".join(lines)
