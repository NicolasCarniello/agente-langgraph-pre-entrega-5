"""Tests offline del agente: sin API key ni red.

Un modelo "guionado" reemplaza al LLM: devuelve, en orden, las decisiones que
le indica cada test (llamar a una herramienta o responder) y registra qué
mensajes recibió. Así se prueba el grafo, el ciclo ReAct, el reintento, la
memoria con SQLite y el recursion_limit de forma determinística.

    pytest -q
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import MessagesState
from pydantic import ValidationError

from agente_pedidos.db import reset_db
from agente_pedidos.graph import AgentState, build_graph
from agente_pedidos.runner import format_trace, run_turn, thread_config
from agente_pedidos.tools import TOOLS, buscar_cliente, buscar_pedidos, consultar_pedido

ROOT = Path(__file__).resolve().parents[1]


class ScriptedChatModel(BaseChatModel):
    """LLM falso: devuelve las respuestas del guion en orden y guarda lo que recibió."""

    script: list[AIMessage]
    received: list[list[BaseMessage]] = []
    bound_tools: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:  # type: ignore[override]
        self.bound_tools = [t.name for t in tools]
        return self

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.received.append(list(messages))
        msg = self.script.pop(0) if self.script else AIMessage("Fin del guion.")
        return ChatResult(generations=[ChatGeneration(message=msg)])


_ids = iter(range(10_000))


def call(name: str, **args: Any) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}])


def answer(text: str) -> AIMessage:
    return AIMessage(text)


@pytest.fixture(autouse=True)
def fresh_db() -> None:
    reset_db()


@pytest.fixture
async def saver(tmp_path: Path):
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "ck.db")) as s:
        yield s


# ---------------------------------------------------------------------------
# Herramientas
# ---------------------------------------------------------------------------
async def test_herramienta_reproduce_la_traza_de_la_consigna() -> None:
    data = json.loads(await buscar_pedidos.ainvoke({"cliente_id": 102}))
    assert data["pedidos"] == 3 and data["total"] == 14500 and data["ultimo_pedido_id"] == 1047


def test_docstrings_y_esquemas_descriptivos() -> None:
    for t in TOOLS:
        assert len(t.description) > 200, f"docstring corto en {t.name}"
        for name, spec in t.args.items():
            assert spec.get("description"), f"{t.name}.{name} sin descripción"
    assert "buscar_cliente" in buscar_pedidos.description  # indica cómo encadenar herramientas


async def test_errores_de_negocio_vuelven_como_json() -> None:
    assert json.loads(await buscar_pedidos.ainvoke({"cliente_id": 999}))["error"] == "CLIENTE_NO_ENCONTRADO"
    assert json.loads(await consultar_pedido.ainvoke({"pedido_id": 1}))["error"] == "PEDIDO_NO_ENCONTRADO"
    ambiguous = json.loads(await buscar_cliente.ainvoke({"consulta": "Juan Pérez"}))
    assert {c["ciudad"] for c in ambiguous["coincidencias"]} == {"Córdoba", "Mendoza"} and "aviso" in ambiguous


async def test_timeout_transitorio_y_reintento() -> None:
    first = json.loads(await buscar_pedidos.ainvoke({"cliente_id": 205}))
    assert first["error"] == "TIMEOUT" and first["reintentable"] is True
    second = json.loads(await buscar_pedidos.ainvoke({"cliente_id": 205}))
    assert second["pedidos"] == 2 and second["total"] == 18900  # el cancelado no suma


async def test_pydantic_valida_los_argumentos(saver: AsyncSqliteSaver) -> None:
    with pytest.raises(ValidationError):
        await buscar_pedidos.ainvoke({"cliente_id": -5})
    # Dentro del grafo, ToolNode devuelve el error de validación al LLM (no corta la
    # ejecución) y el modelo puede corregir los argumentos en la vuelta siguiente.
    model = ScriptedChatModel(
        script=[
            call("buscar_pedidos", cliente_id=-5),
            call("buscar_pedidos", cliente_id=102),
            answer("El cliente 102 tuvo 3 pedidos por $14.500."),
        ]
    )
    trace = await run_turn(build_graph(model, saver), "v", "pedidos del cliente 102")
    obs = [e for e in trace.eventos if e.tipo == "observacion"]
    assert obs[0].error and not obs[1].error and "14.500" in trace.respuesta
    assert isinstance(model.received[1][-1], ToolMessage) and model.received[1][-1].status == "error"


# ---------------------------------------------------------------------------
# Grafo y estado
# ---------------------------------------------------------------------------
def test_estructura_del_grafo() -> None:
    model = ScriptedChatModel(script=[])
    app = build_graph(model)
    graph = app.get_graph()
    assert {"agent", "tools"} <= set(graph.nodes)
    edges = {(e.source, e.target, e.conditional) for e in graph.edges}
    assert ("__start__", "agent", False) in edges
    assert ("tools", "agent", False) in edges  # el ciclo
    assert ("agent", "tools", True) in edges and ("agent", "__end__", True) in edges  # tools_condition
    assert MessagesState in AgentState.__orig_bases__  # type: ignore[attr-defined]
    assert model.bound_tools == ["buscar_cliente", "buscar_pedidos", "consultar_pedido"]  # bind_tools


async def test_respuesta_directa_sin_herramientas(saver: AsyncSqliteSaver) -> None:
    app = build_graph(ScriptedChatModel(script=[answer("¡Hola! ¿En qué te ayudo?")]), saver)
    trace = await run_turn(app, "t", "Hola")
    assert trace.llamadas_herramientas == 0 and trace.respuesta.startswith("¡Hola")


# ---------------------------------------------------------------------------
# Razonamiento multi-paso y ciclo de retorno
# ---------------------------------------------------------------------------
async def test_multipaso_con_reintento(saver: AsyncSqliteSaver) -> None:
    model = ScriptedChatModel(
        script=[
            call("buscar_cliente", consulta="María González"),
            call("buscar_pedidos", cliente_id=205),  # → TIMEOUT
            call("buscar_pedidos", cliente_id=205),  # reintento → OK
            call("consultar_pedido", pedido_id=2026),
            answer("María gastó $18.900; su último pedido (2026) fue una funda y está cancelado."),
        ]
    )
    trace = await run_turn(build_graph(model, saver), "m", "¿Cuánto gastó María González?")
    tools = [e.herramienta for e in trace.eventos if e.tipo == "llamada_herramienta"]
    assert tools == ["buscar_cliente", "buscar_pedidos", "buscar_pedidos", "consultar_pedido"]
    observations = [e for e in trace.eventos if e.tipo == "observacion"]
    assert observations[1].error and observations[1].contenido["error"] == "TIMEOUT"
    assert not observations[2].error and observations[2].contenido["total"] == 18900
    # El LLM recibió la observación del error antes de decidir reintentar.
    seen = model.received[2]
    assert isinstance(seen[-1], ToolMessage) and "TIMEOUT" in str(seen[-1].content)
    assert "18.900" in trace.respuesta and "Usuario" in format_trace(trace)


async def test_pide_aclaracion_y_continua_en_el_mismo_thread(saver: AsyncSqliteSaver) -> None:
    model = ScriptedChatModel(
        script=[
            call("buscar_cliente", consulta="Juan Pérez"),
            answer("Hay dos Juan Pérez: ¿el de Córdoba o el de Mendoza?"),
            call("buscar_pedidos", cliente_id=318),
            answer("El último pedido de Juan Pérez (Mendoza) es el 3185, por $12.750."),
        ]
    )
    app = build_graph(model, saver)
    first = await run_turn(app, "j", "¿Último pedido de Juan Pérez?")
    second = await run_turn(app, "j", "El de Mendoza")
    assert first.respuesta.endswith("?") and "3185" in second.respuesta
    # En el segundo turno el modelo ve la pregunta original y su propia aclaración.
    texts = [str(m.content) for m in model.received[2]]
    assert any("Juan Pérez" in t for t in texts) and any("Córdoba o el de Mendoza" in t for t in texts)


# ---------------------------------------------------------------------------
# Persistencia con SqliteSaver
# ---------------------------------------------------------------------------
async def test_memoria_sobrevive_a_un_reinicio(tmp_path: Path) -> None:
    db_path = str(tmp_path / "memoria.db")
    async with AsyncSqliteSaver.from_conn_string(db_path) as s1:
        app1 = build_graph(
            ScriptedChatModel(
                script=[
                    call("buscar_pedidos", cliente_id=102),
                    answer("El cliente 102 tuvo 3 pedidos por $14.500."),
                ]
            ),
            s1,
        )
        await run_turn(app1, "cliente-102", "¿Cuántos pedidos tuvo el cliente 102?")

    # "Reinicio": nueva conexión, nuevo grafo, mismo archivo y mismo thread_id.
    model2 = ScriptedChatModel(
        script=[answer("Hablábamos del cliente 102 (3 pedidos, $14.500)."), answer("No tengo contexto previo.")]
    )
    async with AsyncSqliteSaver.from_conn_string(db_path) as s2:
        app2 = build_graph(model2, s2)
        state = await app2.aget_state(thread_config("cliente-102"))
        assert len(state.values["messages"]) == 4  # humano, llamada, observación, respuesta
        await run_turn(app2, "cliente-102", "¿De qué cliente hablábamos?")
        await run_turn(app2, "otro-thread", "¿De qué cliente hablábamos?")
    with_memory, without_memory = model2.received
    assert any("cliente 102" in str(m.content) for m in with_memory)
    assert not any(
        "cliente 102" in str(m.content)
        for m in without_memory
        if not isinstance(m, HumanMessage) or "hablábamos" not in str(m.content)
    )


async def test_recorte_de_contexto(saver: AsyncSqliteSaver) -> None:
    model = ScriptedChatModel(script=[answer(f"r{i}") for i in range(12)])
    app = build_graph(model, saver, max_context_messages=6)
    for i in range(12):
        await run_turn(app, "largo", f"pregunta {i}")
    last = model.received[-1]
    assert len(last) <= 1 + 6  # system + ventana
    assert isinstance(last[1], HumanMessage)  # la ventana arranca en un mensaje del usuario
    state = await app.aget_state(thread_config("largo"))
    assert len(state.values["messages"]) == 24  # el checkpoint conserva todo


# ---------------------------------------------------------------------------
# Bucles infinitos
# ---------------------------------------------------------------------------
async def test_recursion_limit_corta_bucles(saver: AsyncSqliteSaver) -> None:
    model = ScriptedChatModel(script=[call("buscar_pedidos", cliente_id=102) for _ in range(50)])
    trace = await run_turn(build_graph(model, saver), "loop", "loop", recursion_limit=10)
    assert trace.eventos[-1].tipo == "limite_recursion"
    assert trace.llamadas_herramientas <= 5 and len(model.received) <= 5


# ---------------------------------------------------------------------------
# Repositorio
# ---------------------------------------------------------------------------
def test_credenciales_fuera_del_repo() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in ignored and "*.db" in ignored
    pattern = re.compile(r"(AIza[0-9A-Za-z_\-]{30,}|sk-[A-Za-z0-9_\-]{20,}|sk-ant-[A-Za-z0-9_\-]{20,})")
    try:
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except Exception:
        files = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*.py")]
    for f in files:
        p = ROOT / f
        if p.exists() and p.suffix in {".py", ".md", ".json", ".log", ".toml", ".txt", ".example"}:
            assert not pattern.search(p.read_text(encoding="utf-8", errors="ignore")), f"posible clave en {f}"
