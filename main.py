"""Chat interactivo con el agente. La memoria persiste en checkpoints.db.

Uso:
    python main.py                          # thread "sesion-1"
    python main.py --thread cliente-102     # retoma (o empieza) esa conversación
    python main.py --thread x --traza       # muestra cada paso del ciclo ReAct

Comandos dentro del chat: /salir, /historial
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from agente_pedidos import config
from agente_pedidos.graph import build_graph
from agente_pedidos.runner import format_trace, run_turn, thread_config


async def chat(thread_id: str, show_trace: bool) -> None:
    llm = config.get_llm()
    async with AsyncSqliteSaver.from_conn_string(str(config.CHECKPOINT_DB)) as saver:
        app = build_graph(llm, saver)
        state = await app.aget_state(thread_config(thread_id))
        previous = len(state.values.get("messages", [])) if state.values else 0
        print(f"Thread '{thread_id}' — {previous} mensajes previos en memoria. Escribí /salir para terminar.\n")
        while True:
            try:
                text = (await asyncio.to_thread(input, "Vos: ")).strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
            if text == "/salir":
                break
            if text == "/historial":
                state = await app.aget_state(thread_config(thread_id))
                for m in state.values.get("messages", []):
                    print(f"  [{m.type}] {str(m.content)[:120]}")
                continue
            trace = await run_turn(app, thread_id, text)
            if show_trace:
                print(format_trace(trace))
            print(f"Agente: {trace.respuesta}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Agente de pedidos con memoria persistente")
    parser.add_argument("--thread", default="sesion-1", help="thread_id de la conversación")
    parser.add_argument("--traza", action="store_true", help="mostrar los pasos del ciclo ReAct")
    args = parser.parse_args()
    try:
        asyncio.run(chat(args.thread, args.traza))
    except RuntimeError as exc:
        print(f"Error: {exc}")
        sys.exit(2)


if __name__ == "__main__":
    main()
