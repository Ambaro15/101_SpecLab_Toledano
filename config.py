"""Configuracion central de 101_SpecLab.

Proveedor por defecto: Google Gemini (AI Studio), porque ofrece clave gratuita
sin tarjeta y cubre a la vez chat y embeddings, que es lo que necesita el RAG.
Se puede cambiar a OpenAI con las variables de entorno, sin tocar codigo.

Las credenciales se leen de variables de entorno (.env en local, Secrets en
Streamlit Community Cloud). Nunca deben escribirse en el codigo ni subirse al
repositorio.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = Path(os.getenv("CORPUS_DIR", str(BASE_DIR / "corpus")))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", str(BASE_DIR / "chroma_db")))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "speclab_tech_corpus")


def _normaliza_proveedor(valor: str) -> str:
    valor = valor.strip().lower()
    if valor in {"google", "gemini", "google_genai", "googlegenai"}:
        return "google"
    if valor in {"huggingface", "hf", "local"}:
        return "huggingface"
    return valor


# Modelos por defecto segun proveedor. Los ids de Gemini cambian con frecuencia:
# si uno deja de existir, comprueba cuales tienes disponibles con
#     python -m tools.list_models
_LLM_POR_DEFECTO = {
    "google": "gemini-3.8-flash",
    "openai": "gpt-4o-mini",
}
_EMBEDDINGS_POR_DEFECTO = {
    "google": "gemini-embedding-2",
    "openai": "text-embedding-3-small",
    "huggingface": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}

LLM_PROVIDER = _normaliza_proveedor(os.getenv("LLM_PROVIDER", "google"))
LLM_MODEL = os.getenv("LLM_MODEL") or _LLM_POR_DEFECTO.get(LLM_PROVIDER, "")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))

# Modelos que ofrece el selector de la interfaz. El configurado va primero.
# Ids verificados contra la API con `python -m tools.list_models`. Los alias
# 'gemini-flash-latest' y 'gemini-pro-latest' NO existen para esta clave, asi que
# no se ofrecen: el selector solo debe listar modelos que respondan.
_CATALOGO = {
    "google": ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-2.5-pro"],
    "openai": ["gpt-4o-mini", "gpt-4o"],
}
MODELOS = [LLM_MODEL] + [
    m for m in _CATALOGO.get(LLM_PROVIDER, []) if m != LLM_MODEL
]

EMBEDDINGS_PROVIDER = _normaliza_proveedor(os.getenv("EMBEDDINGS_PROVIDER", "google"))
EMBEDDINGS_MODEL = os.getenv("EMBEDDINGS_MODEL") or _EMBEDDINGS_POR_DEFECTO.get(
    EMBEDDINGS_PROVIDER, ""
)

# El corpus se indexa sin fragmentar: un documento por fichero Markdown. Por eso
# no hay parametros de troceado ni solapamiento.
# RAG_K son documentos completos recuperados por consulta, no trozos.
RAG_K = int(os.getenv("RAG_K", "3"))
# Documentos por lote al indexar: evita peticiones demasiado grandes y los
# limites de ratio del tier gratuito.
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))

# Gemini genera vectores asimetricos segun el uso: el mismo texto se proyecta de
# forma distinta si es un documento a indexar o una consulta a resolver. Hay que
# indicarselo o la recuperacion pierde calidad.
TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_QUERY = "RETRIEVAL_QUERY"

# Credencial necesaria por proveedor.
_CREDENCIAL = {"google": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}


# ---------------------------------------------------------------------------
# Fabricas de modelo
# ---------------------------------------------------------------------------
class CredencialAusente(RuntimeError):
    """No hay clave de API ni en la interfaz ni en el entorno."""


def resolver_api_key(api_key: str | None = None) -> str:
    """Clave efectiva: la que se pasa (interfaz) o, si no, la del entorno.

    La clave NUNCA se escribe en os.environ: en un despliegue compartido eso la
    filtraria a las demas sesiones.
    """
    clave = (api_key or "").strip() or os.getenv(_CREDENCIAL.get(LLM_PROVIDER, ""), "")
    clave = (clave or "").strip()
    if not clave:
        raise CredencialAusente(
            f"No hay clave de API. Introducela en la barra lateral o define "
            f"{_CREDENCIAL.get(LLM_PROVIDER, 'la variable de entorno')}."
        )
    return clave


@lru_cache(maxsize=8)
def get_llm(
    api_key: str | None = None,
    modelo: str | None = None,
    temperature: float | None = None,
):
    """Devuelve el chat model.

    `api_key` y `modelo` llegan de la interfaz; si no, se usan los del entorno.
    """
    temp = LLM_TEMPERATURE if temperature is None else temperature
    nombre = modelo or LLM_MODEL
    clave = resolver_api_key(api_key)

    if LLM_PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=nombre, temperature=temp, google_api_key=clave
        )

    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=nombre, temperature=temp, api_key=clave)

    raise ValueError(
        f"LLM_PROVIDER no soportado: {LLM_PROVIDER!r}. Usa 'google' u 'openai'."
    )


@lru_cache(maxsize=8)
def get_embeddings(task_type: str | None = None, api_key: str | None = None):
    """Devuelve el modelo de embeddings para el corpus tecnico.

    'google' y 'openai' usan la API; 'huggingface' descarga un modelo local
    (sin coste, pero arrastra torch y consume memoria en el despliegue).

    `task_type` solo lo aplica Gemini: TASK_DOCUMENT al indexar y TASK_QUERY al
    consultar. Los demas proveedores lo ignoran.
    """
    if EMBEDDINGS_PROVIDER == "google":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        modelo = EMBEDDINGS_MODEL
        if not modelo.startswith("models/"):
            modelo = f"models/{modelo}"
        extra = {"task_type": task_type} if task_type else {}
        return GoogleGenerativeAIEmbeddings(
            model=modelo, google_api_key=resolver_api_key(api_key), **extra
        )

    if EMBEDDINGS_PROVIDER == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=EMBEDDINGS_MODEL, api_key=resolver_api_key(api_key))

    if EMBEDDINGS_PROVIDER == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name=EMBEDDINGS_MODEL)

    raise ValueError(
        f"EMBEDDINGS_PROVIDER no soportado: {EMBEDDINGS_PROVIDER!r}. "
        "Usa 'google', 'openai' o 'huggingface'."
    )


# ---------------------------------------------------------------------------
# Diagnostico para la interfaz
# ---------------------------------------------------------------------------
def falta_credencial(api_key: str | None = None) -> str | None:
    """Nombre de la variable que falta, o None si hay clave (interfaz o entorno)."""
    if (api_key or "").strip():
        return None
    necesarias = {
        _CREDENCIAL[p]
        for p in (LLM_PROVIDER, EMBEDDINGS_PROVIDER)
        if p in _CREDENCIAL
    }
    for nombre in sorted(necesarias):
        if not os.getenv(nombre):
            return nombre
    return None


def describe_config(modelo: str | None = None) -> dict[str, str]:
    return {
        "LLM": f"{LLM_PROVIDER} / {modelo or LLM_MODEL}",
        "Embeddings": f"{EMBEDDINGS_PROVIDER} / {EMBEDDINGS_MODEL}",
        "Coleccion": COLLECTION_NAME,
        "Corpus": str(CORPUS_DIR),
        "Indice": str(CHROMA_DIR),
    }
