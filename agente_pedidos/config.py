"""Configuración leída de variables de entorno (.env). Ninguna clave va en el código."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DB = Path(os.getenv("CHECKPOINT_DB", BASE_DIR / "checkpoints.db"))
TRACES_DIR = Path(os.getenv("TRACES_DIR", BASE_DIR / "trazas"))

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()
_DEFAULT_MODEL = {
    "gemini": "gemini-flash-latest",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-5-5",
}
LLM_MODEL = os.getenv("LLM_MODEL", _DEFAULT_MODEL.get(LLM_PROVIDER, ""))
_KEY_FOR = {"gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}

# Techo de pasos por turno: cada vuelta agente → herramientas → agente consume 2.
RECURSION_LIMIT = int(os.getenv("RECURSION_LIMIT", "10"))
# Mensajes máximos que se envían al LLM (el historial completo queda en el checkpoint).
MAX_CONTEXT_MESSAGES = int(os.getenv("MAX_CONTEXT_MESSAGES", "30"))
# Límite de llamadas por segundo al LLM (la capa gratuita de Gemini tiene un tope por minuto).
LLM_REQUESTS_PER_SECOND = float(os.getenv("LLM_REQUESTS_PER_SECOND", "0.15"))


def require_api_key() -> None:
    var = _KEY_FOR.get(LLM_PROVIDER)
    if var is None:
        raise ValueError(f"LLM_PROVIDER desconocido: {LLM_PROVIDER}")
    if not os.getenv(var):
        raise RuntimeError(
            f"Falta la variable de entorno {var}. Copiá .env.example a .env y completala (el .env no se sube a Git)."
        )


def get_llm() -> BaseChatModel:
    """LLM según LLM_PROVIDER. Gemini es el valor por defecto porque tiene capa gratuita."""
    from langchain_core.rate_limiters import InMemoryRateLimiter

    require_api_key()
    limiter = InMemoryRateLimiter(requests_per_second=LLM_REQUESTS_PER_SECOND, max_bucket_size=3)
    if LLM_PROVIDER == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        # Los modelos Gemini recientes no aceptan temperature: se deja el valor del modelo.
        return ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=None, max_retries=4, rate_limiter=limiter)
    # langchain-openai / langchain-anthropic son opcionales: se tipa el resultado
    # explícitamente para que mypy pase esté o no instalado el paquete.
    model: BaseChatModel
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(model=LLM_MODEL, temperature=0, max_retries=4, rate_limiter=limiter)
        return model
    from langchain_anthropic import ChatAnthropic

    model = ChatAnthropic(  # type: ignore[call-arg, unused-ignore]
        model=LLM_MODEL, temperature=0, max_retries=4, rate_limiter=limiter
    )
    return model
