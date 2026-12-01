"""Grafo ReAct: agente (LLM con herramientas) ⇄ herramientas, con checkpointer.

    START → agent ──tools_condition──► tools ──► agent  (ciclo)
                  └──────────────────► END              (respuesta final)

- El estado hereda de MessagesState: `messages` usa el reducer add_messages, así
  que cada nodo AGREGA mensajes en lugar de reemplazar el historial.
- No hay rutas manuales if/else: el LLM decide si llama a una herramienta y
  `tools_condition` enruta según haya o no `tool_calls` en su respuesta.
- El checkpointer guarda el estado después de cada nodo: con el mismo
  `thread_id`, la conversación continúa (incluso después de reiniciar el proceso).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AnyMessage, BaseMessage, SystemMessage, trim_messages
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from agente_pedidos import config
from agente_pedidos.tools import TOOLS

SYSTEM_PROMPT = """Sos un asistente de atención al cliente de Andes Pay que consulta la base de pedidos.

Reglas:
1. Para cualquier dato de clientes o pedidos usá las herramientas. NUNCA inventes cantidades, montos, fechas ni productos.
2. Podés encadenar varias herramientas: por ejemplo, buscar_cliente para obtener el ID y después buscar_pedidos.
3. Si una herramienta devuelve un error con "reintentable": true, volvé a llamarla con los mismos argumentos (hasta 2 reintentos). Si sigue fallando, explicá el problema.
4. Si una herramienta devuelve varias coincidencias o falta un dato para continuar, preguntale al usuario en vez de suponer.
5. Usá el contexto de la conversación: si el usuario dice "¿y el último?" o "ese cliente", se refiere a lo que se habló antes.
6. Respondé en español rioplatense, breve y claro. Los montos en pesos con separador de miles: $14.500."""


class AgentState(MessagesState):
    """Estado del agente. Hereda `messages: Annotated[list[AnyMessage], add_messages]`."""


type AgentGraph = CompiledStateGraph[AgentState, None, AgentState, AgentState]


def build_graph(
    llm: BaseChatModel,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    tools: Sequence[BaseTool] = TOOLS,
    max_context_messages: int = config.MAX_CONTEXT_MESSAGES,
) -> AgentGraph:
    """Construye y compila el grafo ReAct."""
    model = llm.bind_tools(list(tools))

    def context_window(messages: list[AnyMessage]) -> list[BaseMessage]:
        """Evita el 'estado sucio': al LLM solo le llegan los últimos mensajes.

        El historial completo queda guardado en el checkpoint; el recorte empieza
        siempre en un mensaje del usuario para no separar una llamada a una
        herramienta de su resultado.
        """
        return trim_messages(
            messages,
            max_tokens=max_context_messages,
            token_counter=len,  # cuenta mensajes, no tokens
            strategy="last",
            start_on="human",
            allow_partial=False,
        )

    async def call_model(state: AgentState, config: RunnableConfig) -> dict[str, list[BaseMessage]]:
        """Nodo del modelo: razona y decide si responde o llama a una herramienta."""
        messages = [SystemMessage(SYSTEM_PROMPT), *context_window(state["messages"])]
        response = await model.ainvoke(messages, config)
        return {"messages": [response]}

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    # handle_tool_errors: si los argumentos no validan (p. ej. cliente_id=-1),
    # el error vuelve al LLM como mensaje de herramienta en lugar de cortar el grafo.
    workflow.add_node("tools", ToolNode(list(tools), handle_tool_errors=True))
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    workflow.add_edge("tools", "agent")
    return workflow.compile(checkpointer=checkpointer)
