"""Corre los escenarios de prueba y genera la traza ReAct en trazas/ (.json y .log).

Uso:
    python demo.py

Escenarios:
1. consigna   — "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" y,
                en el mismo thread, "¿Y el último?" (memoria dentro de la sesión).
2. multipaso  — pregunta por nombre: buscar_cliente → buscar_pedidos (falla con
                TIMEOUT y el agente reintenta) → consultar_pedido.
3. aclaracion — "Juan Pérez" existe en dos ciudades: el agente pregunta cuál y
                sigue con la respuesta del usuario.
4. memoria    — se CIERRA el checkpointer, se abre uno nuevo sobre el mismo
                archivo SQLite y se retoma el thread del escenario 1 (resiliencia
                de estado). Control: un thread nuevo no recuerda nada.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agente_pedidos import config
from agente_pedidos.db import reset_db
from agente_pedidos.graph import build_graph
from agente_pedidos.runner import TurnTrace, format_trace, run_turn

DEMO_DB = config.TRACES_DIR / "checkpoints_demo.db"
Check = Callable[[list[TurnTrace]], tuple[bool, str]]


@dataclass(slots=True)
class Scenario:
    nombre: str
    thread_id: str
    preguntas: list[str]
    check: Check
    reabrir_checkpointer: bool = False


def _tools(traces: list[TurnTrace]) -> list[str]:
    return [e.herramienta or "" for t in traces for e in t.eventos if e.tipo == "llamada_herramienta"]


def _check_consigna(tr: list[TurnTrace]) -> tuple[bool, str]:
    first, second = tr
    ok = (
        "buscar_pedidos" in _tools([first])
        and "3" in first.respuesta
        and "14.500" in first.respuesta.replace("14500", "14.500")
        and ("1047" in second.respuesta or "4.000" in second.respuesta or "4000" in second.respuesta)
    )
    return ok, "respondió 3 pedidos / $14.500 y, en el mismo thread, entendió '¿y el último?'"


def _check_multipaso(tr: list[TurnTrace]) -> tuple[bool, str]:
    (t,) = tr
    tools = _tools(tr)
    errores = [e for e in t.eventos if e.tipo == "observacion" and e.error]
    ok = (
        t.llamadas_herramientas >= 3
        and tools[0] == "buscar_cliente"
        and tools.count("buscar_pedidos") >= 2  # el TIMEOUT obligó a reintentar
        and bool(errores)
        and "18.900" in t.respuesta.replace("18900", "18.900")
    )
    return ok, f"{t.llamadas_herramientas} llamadas a herramientas ({' → '.join(tools)}), con reintento tras TIMEOUT"


def _check_aclaracion(tr: list[TurnTrace]) -> tuple[bool, str]:
    first, second = tr
    pregunto = "?" in first.respuesta and ("Córdoba" in first.respuesta or "Mendoza" in first.respuesta)
    ok = (
        pregunto
        and "buscar_pedidos" in _tools([second])
        and ("3185" in second.respuesta or "12.750" in second.respuesta.replace("12750", "12.750"))
    )
    return ok, "pidió aclaración ante dos 'Juan Pérez' y continuó con la respuesta del usuario"


def _check_memoria(tr: list[TurnTrace]) -> tuple[bool, str]:
    (t,) = tr
    ok = ("102" in t.respuesta or "Lucía" in t.respuesta) and "14.500" in t.respuesta.replace("14500", "14.500")
    return ok, "con un checkpointer nuevo sobre el mismo SQLite, recordó la sesión anterior"


SCENARIOS = [
    Scenario(
        "consigna",
        "cliente-102",
        [
            "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?",
            "¿Y el último?",
        ],
        _check_consigna,
    ),
    Scenario(
        "multipaso",
        "multipaso-maria",
        [
            "¿Cuánto gastó en total María González y qué compró en su último pedido?",
        ],
        _check_multipaso,
    ),
    Scenario(
        "aclaracion",
        "aclaracion-juan",
        [
            "¿Cuál fue el último pedido de Juan Pérez y cuánto salió?",
            "El de Mendoza.",
        ],
        _check_aclaracion,
    ),
    Scenario(
        "memoria",
        "cliente-102",
        [
            "¿Me recordás de qué cliente estábamos hablando y cuánto sumaban sus pedidos?",
        ],
        _check_memoria,
        reabrir_checkpointer=True,
    ),
]


async def run_demo(llm: BaseChatModel) -> int:
    config.TRACES_DIR.mkdir(exist_ok=True)
    DEMO_DB.unlink(missing_ok=True)  # demo reproducible: threads nuevos
    reset_db()  # vuelve a armar el TIMEOUT del cliente 205

    results, logs, all_ok = [], [], True
    saver_cm = AsyncSqliteSaver.from_conn_string(str(DEMO_DB))
    saver = await saver_cm.__aenter__()
    try:
        app = build_graph(llm, saver)
        for sc in SCENARIOS:
            if sc.reabrir_checkpointer:
                # Simula un reinicio: se cierra la conexión y se abre otra sobre el mismo archivo.
                await saver_cm.__aexit__(None, None, None)
                saver_cm = AsyncSqliteSaver.from_conn_string(str(DEMO_DB))
                saver = await saver_cm.__aenter__()
                app = build_graph(llm, saver)
            traces = [await run_turn(app, sc.thread_id, q) for q in sc.preguntas]
            ok, detalle = sc.check(traces)
            all_ok &= ok
            print(f"\n{'✅' if ok else '❌'} Escenario '{sc.nombre}' (thread_id={sc.thread_id}): {detalle}")
            for t in traces:
                text = format_trace(t)
                print(text)
                logs.append(f"### Escenario: {sc.nombre}\n{text}\n")
            results.append(
                {"escenario": sc.nombre, "ok": ok, "detalle": detalle, "turnos": [t.to_dict() for t in traces]}
            )

        # Control: un thread distinto NO tiene memoria de la sesión anterior.
        control = await run_turn(app, "thread-nuevo", SCENARIOS[-1].preguntas[0])
        sin_memoria = "14.500" not in control.respuesta.replace("14500", "14.500")
        print(f"\n{'✅' if sin_memoria else '❌'} Control: un thread_id nuevo no recuerda la sesión")
        print(format_trace(control))
        logs.append(f"### Control: thread nuevo, sin memoria\n{format_trace(control)}\n")
        results.append({"escenario": "control_sin_memoria", "ok": sin_memoria, "turnos": [control.to_dict()]})
        all_ok &= sin_memoria
    finally:
        await saver_cm.__aexit__(None, None, None)

    meta = {
        "llm": f"{config.LLM_PROVIDER}:{config.LLM_MODEL}",
        "recursion_limit": config.RECURSION_LIMIT,
        "checkpointer": "AsyncSqliteSaver",
        "todas_ok": all_ok,
    }
    (config.TRACES_DIR / "traza_react.json").write_text(
        json.dumps({**meta, "escenarios": results}, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    (config.TRACES_DIR / "traza_react.log").write_text(
        f"LLM: {meta['llm']} | recursion_limit={meta['recursion_limit']} | checkpointer=AsyncSqliteSaver\n\n"
        + "\n".join(logs),
        encoding="utf-8",
    )
    print(
        f"\n{'TODOS LOS ESCENARIOS OK' if all_ok else 'HAY ESCENARIOS CON FALLAS'} — "
        f"trazas en {config.TRACES_DIR.name}/traza_react.json y traza_react.log"
    )
    return 0 if all_ok else 1


def main() -> None:
    try:
        llm = config.get_llm()
    except RuntimeError as exc:
        print(f"Error: {exc}")
        sys.exit(2)
    sys.exit(asyncio.run(run_demo(llm)))


if __name__ == "__main__":
    main()
