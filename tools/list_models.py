"""Lista los modelos disponibles para tu clave.

Los identificadores de Gemini cambian con frecuencia y los antiguos se retiran:
si una llamada falla con 404 o "model not found", ejecuta esto y copia un id de
la lista a LLM_MODEL o EMBEDDINGS_MODEL en el fichero .env.

Uso:
    python -m tools.list_models
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from config import LLM_MODEL, EMBEDDINGS_MODEL, LLM_PROVIDER  # noqa: E402


def listar_google() -> int:
    try:
        from google import genai
    except ImportError:
        print(
            "Falta el paquete 'google-genai'. Instalalo con:\n"
            "    pip install google-genai"
        )
        return 1

    clave = os.getenv("GOOGLE_API_KEY")
    if not clave:
        print("Falta GOOGLE_API_KEY en el entorno o en .env.")
        return 1

    cliente = genai.Client(api_key=clave)
    chat: list[str] = []
    embed: list[str] = []

    for modelo in cliente.models.list():
        acciones = set(getattr(modelo, "supported_actions", None) or [])
        nombre = (modelo.name or "").removeprefix("models/")
        if "embedContent" in acciones:
            embed.append(nombre)
        if "generateContent" in acciones:
            chat.append(nombre)

    print(f"\nModelos de chat disponibles ({len(chat)}):")
    for n in sorted(chat):
        print(f"  {'->' if n == LLM_MODEL else '  '} {n}")

    print(f"\nModelos de embeddings disponibles ({len(embed)}):")
    for n in sorted(embed):
        print(f"  {'->' if n == EMBEDDINGS_MODEL else '  '} {n}")

    print("\n'->' marca el modelo configurado ahora mismo.")
    return 0


def listar_openai() -> int:
    try:
        from openai import OpenAI
    except ImportError:
        print("Falta el paquete 'openai'.")
        return 1

    if not os.getenv("OPENAI_API_KEY"):
        print("Falta OPENAI_API_KEY en el entorno o en .env.")
        return 1

    for modelo in sorted(m.id for m in OpenAI().models.list()):
        print(f"  {'->' if modelo in (LLM_MODEL, EMBEDDINGS_MODEL) else '  '} {modelo}")
    return 0


if __name__ == "__main__":
    print(f"Proveedor configurado: {LLM_PROVIDER}")
    sys.exit(listar_google() if LLM_PROVIDER == "google" else listar_openai())
