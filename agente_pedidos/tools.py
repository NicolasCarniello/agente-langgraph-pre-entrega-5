"""Herramientas del agente.

El LLM elige qué herramienta usar leyendo SOLO el nombre, el docstring y la
descripción de cada argumento, así que los docstrings dicen qué hace la
herramienta, cuándo usarla, qué devuelve y qué hacer ante cada error.

Las herramientas nunca lanzan excepciones hacia el agente por errores de
negocio: devuelven un JSON con "error", "mensaje" y "accion_sugerida", para
que el modelo pueda reintentar, pedir aclaración o explicar el problema.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field

from agente_pedidos import db as database

type JsonDict = dict[str, Any]


def _dump(data: JsonDict) -> str:
    return json.dumps(data, ensure_ascii=False)


def _error(code: str, mensaje: str, accion: str, **extra: Any) -> str:
    return _dump({"error": code, "mensaje": mensaje, "accion_sugerida": accion, **extra})


# ---------------------------------------------------------------------------
# buscar_cliente
# ---------------------------------------------------------------------------
class BuscarClienteInput(BaseModel):
    consulta: str = Field(
        ...,
        min_length=2,
        max_length=100,
        description="Nombre, apellido, email o ciudad del cliente. Ej.: 'María González' o 'Juan Pérez Córdoba'.",
    )


@tool(args_schema=BuscarClienteInput)
async def buscar_cliente(consulta: str) -> str:
    """Busca clientes por nombre, apellido, email o ciudad y devuelve su cliente_id.

    Usala cuando el usuario se refiera a un cliente por su nombre (o email/ciudad)
    en lugar de por su ID numérico: las demás herramientas necesitan el cliente_id.

    Devuelve un JSON con "coincidencias": lista de {cliente_id, nombre, email, ciudad}.
    - Si hay UNA coincidencia, usá ese cliente_id.
    - Si hay VARIAS (por ejemplo dos personas con el mismo nombre), NO elijas una:
      preguntale al usuario cuál es, mostrando la ciudad o el email de cada una.
    - Si no hay coincidencias devuelve error CLIENTE_NO_ENCONTRADO.
    """
    clientes = await database.db.find_clients(consulta)
    if not clientes:
        return _error(
            "CLIENTE_NO_ENCONTRADO",
            f"No hay clientes que coincidan con '{consulta}'.",
            "Pedile al usuario el nombre completo, el email o el ID del cliente.",
        )
    data: JsonDict = {
        "coincidencias": [
            {"cliente_id": c.cliente_id, "nombre": c.nombre, "email": c.email, "ciudad": c.ciudad} for c in clientes
        ]
    }
    if len(clientes) > 1:
        data["aviso"] = "Hay varias coincidencias: preguntale al usuario cuál es antes de seguir."
    return _dump(data)


# ---------------------------------------------------------------------------
# buscar_pedidos
# ---------------------------------------------------------------------------
class BuscarPedidosInput(BaseModel):
    cliente_id: int = Field(..., gt=0, description="ID numérico del cliente (ej.: 102).")
    estado: Literal["entregado", "en_camino", "cancelado"] | None = Field(
        None,
        description="Opcional: filtra por estado del pedido. Omitilo para traer todos.",
    )


@tool(args_schema=BuscarPedidosInput)
async def buscar_pedidos(cliente_id: int, estado: str | None = None) -> str:
    """Consulta la base de pedidos de un cliente y devuelve un resumen.

    Usala para responder cuántos pedidos tiene un cliente, cuánto gastó en total,
    cuál fue su último pedido o qué pedidos tiene en un estado dado. Necesita el
    cliente_id numérico: si solo tenés el nombre, usá antes buscar_cliente.

    Devuelve un JSON con: cliente_id, cliente, pedidos (cantidad), total (en pesos,
    sin contar los pedidos cancelados), moneda, ultimo_pedido_id y "detalle"
    (lista de {pedido_id, fecha, estado, monto}, del más viejo al más nuevo).
    Para ver los productos de un pedido, usá consultar_pedido.

    Errores posibles:
    - TIMEOUT (reintentable=true): la base no respondió. Volvé a llamar a esta
      herramienta con los mismos argumentos (hasta 2 reintentos).
    - CLIENTE_NO_ENCONTRADO: el ID no existe. No inventes datos.
    """
    cliente = await database.db.get_client(cliente_id)
    if cliente is None:
        return _error(
            "CLIENTE_NO_ENCONTRADO",
            f"No existe el cliente {cliente_id}.",
            "Verificá el ID con el usuario o buscalo por nombre con buscar_cliente.",
        )
    try:
        pedidos = await database.db.orders_for(cliente_id)
    except database.DatabaseTimeoutError as exc:
        return _error(
            "TIMEOUT",
            f"La base de pedidos no respondió ({exc}).",
            "Reintentá la misma llamada.",
            reintentable=True,
        )
    if estado:
        pedidos = [p for p in pedidos if p.estado == estado]
    return _dump(
        {
            "cliente_id": cliente_id,
            "cliente": cliente.nombre,
            "pedidos": len(pedidos),
            "total": sum(p.monto for p in pedidos if p.estado != "cancelado"),
            "moneda": "ARS",
            "ultimo_pedido_id": pedidos[-1].pedido_id if pedidos else None,
            "detalle": [
                {"pedido_id": p.pedido_id, "fecha": p.fecha.isoformat(), "estado": p.estado, "monto": p.monto}
                for p in pedidos
            ],
        }
    )


# ---------------------------------------------------------------------------
# consultar_pedido
# ---------------------------------------------------------------------------
class ConsultarPedidoInput(BaseModel):
    pedido_id: int = Field(..., gt=0, description="ID numérico del pedido (ej.: 1047).")


@tool(args_schema=ConsultarPedidoInput)
async def consultar_pedido(pedido_id: int) -> str:
    """Devuelve el detalle de UN pedido: fecha, estado, monto y productos comprados.

    Usala cuando el usuario pregunte qué compró en un pedido, en qué estado está o
    cuándo se hizo. Necesita el pedido_id: si no lo tenés, obtenelo antes con
    buscar_pedidos (campo "detalle" o "ultimo_pedido_id").

    Devuelve un JSON con pedido_id, cliente_id, fecha, estado, monto, moneda e items.
    Error PEDIDO_NO_ENCONTRADO si el ID no existe.
    """
    pedido = await database.db.get_order(pedido_id)
    if pedido is None:
        return _error(
            "PEDIDO_NO_ENCONTRADO",
            f"No existe el pedido {pedido_id}.",
            "Obtené los IDs válidos con buscar_pedidos.",
        )
    return _dump(
        {
            "pedido_id": pedido.pedido_id,
            "cliente_id": pedido.cliente_id,
            "fecha": pedido.fecha.isoformat(),
            "estado": pedido.estado,
            "monto": pedido.monto,
            "moneda": "ARS",
            "items": list(pedido.items),
        }
    )


TOOLS: list[BaseTool] = [buscar_cliente, buscar_pedidos, consultar_pedido]
