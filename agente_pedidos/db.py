"""Base de datos simulada (en memoria, asíncrona) de clientes y pedidos.

Simula a propósito tres situaciones que el agente tiene que resolver solo:
- Nombres repetidos ("Juan Pérez" en dos ciudades): hay que pedir aclaración.
- Un timeout transitorio (cliente 205): la primera consulta falla y hay que reintentar.
- Datos inexistentes (clientes o pedidos que no existen): hay que avisar sin inventar.
"""

from __future__ import annotations

import asyncio
import unicodedata
from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True, slots=True)
class Cliente:
    cliente_id: int
    nombre: str
    email: str
    ciudad: str


@dataclass(frozen=True, slots=True)
class Pedido:
    pedido_id: int
    cliente_id: int
    fecha: date
    estado: str  # entregado | en_camino | cancelado
    monto: int  # en pesos, sin decimales
    items: tuple[str, ...]


CLIENTES: dict[int, Cliente] = {
    c.cliente_id: c
    for c in (
        Cliente(102, "Lucía Fernández", "lucia.fernandez@example.com", "Mendoza"),
        Cliente(205, "María González", "maria.gonzalez@example.com", "Rosario"),
        Cliente(311, "Juan Pérez", "juan.perez@example.com", "Córdoba"),
        Cliente(318, "Juan Pérez", "jperez@example.com", "Mendoza"),
        Cliente(412, "Carlos Ruiz", "carlos.ruiz@example.com", "Salta"),
    )
}

PEDIDOS: dict[int, Pedido] = {
    p.pedido_id: p
    for p in (
        Pedido(1031, 102, date(2026, 9, 14), "entregado", 4200, ("Yerba 1 kg", "Mate de calabaza")),
        Pedido(1039, 102, date(2026, 10, 22), "entregado", 6300, ("Termo 1 L",)),
        Pedido(1047, 102, date(2026, 11, 18), "en_camino", 4000, ("Bombilla de acero", "Yerba 500 g")),
        Pedido(2010, 205, date(2026, 8, 3), "entregado", 18900, ("Auriculares inalámbricos",)),
        Pedido(2026, 205, date(2026, 11, 2), "cancelado", 7500, ("Funda de celular",)),
        Pedido(3101, 311, date(2026, 10, 9), "entregado", 22000, ("Silla de oficina",)),
        Pedido(3180, 318, date(2026, 7, 30), "entregado", 3100, ("Taza térmica",)),
        Pedido(3185, 318, date(2026, 11, 25), "en_camino", 12750, ("Lámpara de escritorio", "Lámpara LED")),
    )
}


class DatabaseTimeoutError(Exception):
    """La base no respondió a tiempo (error transitorio: se puede reintentar)."""


@dataclass(slots=True)
class FakeDatabase:
    """Base simulada con latencia y fallas transitorias configurables."""

    latency: float = 0.05
    # cliente_id -> cantidad de consultas de pedidos que van a fallar antes de responder bien
    transient_failures: dict[int, int] = field(default_factory=lambda: {205: 1})

    async def find_clients(self, query: str) -> list[Cliente]:
        await asyncio.sleep(self.latency)
        q = _normalize(query)
        return [
            c
            for c in CLIENTES.values()
            if q in _normalize(f"{c.nombre} {c.email} {c.ciudad}")
            or all(part in _normalize(f"{c.nombre} {c.ciudad}") for part in q.split())
        ]

    async def get_client(self, cliente_id: int) -> Cliente | None:
        await asyncio.sleep(self.latency)
        return CLIENTES.get(cliente_id)

    async def orders_for(self, cliente_id: int) -> list[Pedido]:
        await asyncio.sleep(self.latency)
        if self.transient_failures.get(cliente_id, 0) > 0:
            self.transient_failures[cliente_id] -= 1
            raise DatabaseTimeoutError(f"timeout consultando pedidos del cliente {cliente_id}")
        return sorted((p for p in PEDIDOS.values() if p.cliente_id == cliente_id), key=lambda p: p.fecha)

    async def get_order(self, pedido_id: int) -> Pedido | None:
        await asyncio.sleep(self.latency)
        return PEDIDOS.get(pedido_id)


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in text if not unicodedata.combining(ch)).strip()


# Instancia compartida por las herramientas (se puede reemplazar en los tests).
db = FakeDatabase()


def reset_db(**kwargs: object) -> FakeDatabase:
    """Reinicia la base simulada (p. ej. para volver a provocar el timeout del cliente 205)."""
    global db
    db = FakeDatabase(**kwargs)  # type: ignore[arg-type]
    return db
