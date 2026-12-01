# Pre-entrega 5 — Agente de razonamiento cíclico con memoria persistente

Agente **ReAct** construido con **LangGraph** que atiende consultas sobre clientes y pedidos de una base de datos simulada. El agente:

- **decide solo** qué herramienta usar y cuántas veces, sin rutas `if/else` manuales: el LLM elige y `tools_condition` enruta;
- **encadena herramientas** (por ejemplo, busca al cliente por nombre, después sus pedidos y después el detalle del último);
- **se recupera de errores**: si la base devuelve un `TIMEOUT` transitorio, reintenta, y si hay datos ambiguos (dos clientes con el mismo nombre), pregunta en lugar de suponer;
- **recuerda la conversación** por `thread_id`, guardada en SQLite con `AsyncSqliteSaver`, incluso después de reiniciar el proceso.

Python 3.12+, type hints con `mypy --strict`, todo asíncrono (`asyncio`).

---

## Arquitectura

```mermaid
graph TD;
	__start__([START]):::first
	agent(agent<br/><small>LLM + bind_tools</small>)
	tools(tools<hr/><small>ToolNode: buscar_cliente, buscar_pedidos, consultar_pedido</small>)
	__end__([END]):::last
	__start__ --> agent;
	agent -.->|tools_condition: hay tool_calls| tools;
	agent -.->|tools_condition: respuesta final| __end__;
	tools --> agent;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

_(Generado con `app.get_graph().draw_mermaid()`.)_

| Pieza | Dónde | Qué hace |
|---|---|---|
| Estado | `agente_pedidos/graph.py` → `AgentState(MessagesState)` | `messages` usa el reducer `add_messages`: cada nodo **agrega** mensajes, no reemplaza el historial. |
| Nodo `agent` | `call_model` (async) | Llama al LLM con `bind_tools(TOOLS)`; el LLM responde texto o pide herramientas (`tool_calls`). |
| Nodo `tools` | `ToolNode(TOOLS, handle_tool_errors=True)` | Ejecuta las herramientas pedidas. Si los argumentos no validan, devuelve el error al LLM en vez de cortar el grafo. |
| Arista condicional | `tools_condition` | Si la respuesta del LLM tiene `tool_calls` → `tools`; si no → `END`. |
| Ciclo | `tools → agent` | Después de cada observación, el LLM vuelve a razonar con el resultado. |
| Persistencia | `AsyncSqliteSaver` (`langgraph-checkpoint-sqlite`) | Guarda una "foto" del estado después de cada nodo, por `thread_id`, en `checkpoints.db`. |
| Freno | `recursion_limit=10` en cada invocación | Corta bucles infinitos: si se alcanza, el turno termina con un aviso en lugar de una excepción. |
| Contexto acotado | `trim_messages` en `call_model` | Al LLM le llegan como máximo los últimos 30 mensajes (empezando en uno del usuario); el historial completo queda en el checkpoint. |

### Herramientas (`agente_pedidos/tools.py`)

Las tres usan `@tool(args_schema=...)` con un modelo **Pydantic** (tipos, rangos y descripción de cada argumento) y un **docstring que funciona como contrato** para el LLM: qué hace, cuándo usarla, qué devuelve y qué hacer ante cada error.

| Herramienta | Simula | Errores que devuelve (como JSON, para que el LLM decida) |
|---|---|---|
| `buscar_cliente(consulta)` | Búsqueda de clientes por nombre, email o ciudad | `CLIENTE_NO_ENCONTRADO`; **varias coincidencias** → indica preguntar al usuario |
| `buscar_pedidos(cliente_id, estado?)` | Consulta a la base de pedidos (cantidad, total, último pedido, detalle) | `TIMEOUT` con `reintentable: true` (el cliente 205 falla la primera vez); `CLIENTE_NO_ENCONTRADO` |
| `consultar_pedido(pedido_id)` | Detalle de un pedido (productos, estado, fecha) | `PEDIDO_NO_ENCONTRADO` |

La base (`agente_pedidos/db.py`) está en memoria, con latencia simulada y datos pensados para forzar cada comportamiento: el cliente **102** (el de la traza de la consigna: 3 pedidos, $14.500), **dos "Juan Pérez"** en ciudades distintas y un **timeout transitorio** en el cliente 205.

---

## Cómo levantar el entorno

Requiere **Python 3.12 o superior**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # o: pip install -e ".[dev]"
cp .env.example .env                 # completá GOOGLE_API_KEY
```

### LLM

Por defecto usa **Gemini** (`gemini-flash-latest`) porque tiene capa gratuita: la clave se saca en [aistudio.google.com/apikey](https://aistudio.google.com/apikey). Para usar OpenAI o Anthropic, como sugiere la consigna, se cambia el `.env` sin tocar código:

```bash
LLM_PROVIDER=openai      # + OPENAI_API_KEY    y  pip install langchain-openai
LLM_PROVIDER=anthropic   # + ANTHROPIC_API_KEY y  pip install langchain-anthropic
```

Las claves solo viven en `.env`, que está en `.gitignore` junto con las bases `*.db`. Un test revisa que ningún archivo versionado contenga claves.

### Variables

| Variable | Por defecto | Para qué |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` · `openai` · `anthropic` |
| `RECURSION_LIMIT` | `10` | Techo de pasos por turno |
| `MAX_CONTEXT_MESSAGES` | `30` | Mensajes que se envían al LLM |
| `CHECKPOINT_DB` | `checkpoints.db` | Archivo SQLite de la memoria |
| `LLM_REQUESTS_PER_SECOND` | `0.15` | Limitador de llamadas (respeta el tope por minuto de la capa gratuita) |

---

## Cómo usarlo

### Demo con trazas (lo que se entrega como evidencia)

```bash
python demo.py
```

Corre 4 escenarios, verifica cada uno (✅/❌) y guarda la traza en **`trazas/traza_react.json`** (estructurada, paso a paso) y **`trazas/traza_react.log`** (legible, con el formato de la consigna):

| Escenario | `thread_id` | Qué demuestra |
|---|---|---|
| `consigna` | `cliente-102` | "¿Cuántos pedidos tuvo el cliente 102 y cuál fue el total?" y después "¿Y el último?": la segunda pregunta solo se entiende con la memoria del thread. |
| `multipaso` | `multipaso-maria` | Pregunta por nombre → `buscar_cliente` → `buscar_pedidos` (**falla con TIMEOUT**) → **reintento** → `consultar_pedido` → respuesta. 4 llamadas a herramientas en un turno. |
| `aclaracion` | `aclaracion-juan` | Hay dos "Juan Pérez": el agente **pregunta cuál** y, con la respuesta del usuario, sigue en el mismo thread. |
| `memoria` | `cliente-102` | Se **cierra el checkpointer y se abre uno nuevo** sobre el mismo SQLite (como un reinicio): el agente recuerda la sesión del escenario 1. Control: un `thread_id` nuevo no recuerda nada. |

### Chat interactivo

```bash
python main.py --thread cliente-102            # retoma o empieza esa conversación
python main.py --thread cliente-102 --traza    # muestra cada paso del ciclo ReAct
```

Si salís y volvés a entrar con el mismo `--thread`, la conversación sigue donde quedó (se guarda en `checkpoints.db`). Dentro del chat: `/historial` muestra los mensajes guardados y `/salir` termina.

### Calidad

```bash
pytest -q            # 13 tests offline: grafo, ciclo, reintento, aclaración, memoria, recursion_limit
ruff check .         # lint
mypy agente_pedidos main.py demo.py   # tipado estático en modo strict
```

Los tests reemplazan el LLM por un modelo "guionado" (soporta `bind_tools` y devuelve decisiones predefinidas), así que prueban la arquitectura de forma determinística y sin gastar API. Por ejemplo:
- el LLM recibe la observación de error (`TIMEOUT`) **antes** de decidir reintentar;
- después de cerrar y reabrir el `AsyncSqliteSaver`, el mismo `thread_id` conserva los 4 mensajes del turno anterior, y otro thread no;
- un modelo que llama herramientas sin parar se corta en el `recursion_limit`, y el turno termina con un aviso en lugar de una excepción;
- con un historial largo, al LLM le llega solo la ventana recortada, pero el checkpoint conserva todo.

---

## Estructura

```
agente_pedidos/
  config.py   configuración por variables de entorno y elección del LLM
  db.py       base de datos simulada (async) con fallas transitorias
  tools.py    herramientas @tool con contratos Pydantic
  graph.py    AgentState(MessagesState), nodos, aristas y compilación con checkpointer
  runner.py   ejecución de un turno con astream + traza ReAct (JSON y log)
main.py       chat interactivo con --thread
demo.py       escenarios de prueba → trazas/
tests/        tests offline
trazas/       traza_react.json y traza_react.log (evidencia de ejecución)
```

## Decisiones de diseño

- **`AsyncSqliteSaver` en lugar de `SqliteSaver`.** La consigna pide gestión asíncrona y el grafo se invoca con `ainvoke`/`astream`. `AsyncSqliteSaver` es la versión asíncrona del mismo checkpointer SQLite (mismo paquete, `langgraph-checkpoint-sqlite`), y es la que muestra el ejemplo de la clase.
- **Errores como datos, no como excepciones.** Las herramientas devuelven `{"error", "mensaje", "accion_sugerida"}`. El LLM lee el error y decide si reintentar, pedir aclaración o explicarlo. Los errores de validación de argumentos los captura `ToolNode(handle_tool_errors=True)` y también vuelven al LLM.
- **El estado guarda solo datos.** La conexión a la base y el checkpointer viven fuera del estado; el estado tiene únicamente los mensajes.
- **Prompt de sistema con reglas explícitas** (no inventar datos, cuándo reintentar, cuándo preguntar, usar el contexto). Se agrega en cada llamada al modelo, pero no se guarda en el historial.
