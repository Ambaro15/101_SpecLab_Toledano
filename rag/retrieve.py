"""Recuperacion selectiva del corpus tecnico (rubrica 6).

Se invoca solo cuando hace falta conocimiento tecnico nuevo, es decir al generar
o actualizar el documento tecnico. Nunca en cada mensaje de la conversacion.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import List

from langchain_core.documents import Document

from config import RAG_K, TASK_QUERY
from models.schemas import SourceRef
from rag.ingest import IndiceNoDisponible, get_vectorstore

__all__ = [
    "IndiceNoDisponible",
    "format_context",
    "fuentes_no_recuperadas",
    "retrieve_for_queries",
    "sources_from_docs",
]


def _ruta(doc: Document) -> str:
    """Ruta del documento dentro del corpus, con su categoria incluida.

    El corpus tiene 46 documentos repartidos en 10 carpetas, asi que el nombre
    del fichero no identifica la procedencia por si solo: se cita la ruta
    completa (por ejemplo `03_frontend/react.md`).
    """
    return str(
        doc.metadata.get("doc_id") or doc.metadata.get("source") or "desconocido"
    )


def retrieve_for_queries(
    consultas: List[str], k: int | None = None, api_key: str | None = None
) -> List[Document]:
    """Lanza una busqueda por consulta y devuelve los fragmentos sin duplicados.

    Consulta con TASK_QUERY: el mismo texto se proyecta de forma distinta segun
    sea documento o consulta, y usar el tipo equivocado degrada la recuperacion.

    Lanza IndiceNoDisponible si el corpus no esta indexado, y propaga el error
    del proveedor si fallan TODAS las consultas: un documento tecnico generado
    sin contexto por un fallo silencioso es peor que un error visible.
    """
    if not consultas:
        return []

    vs = get_vectorstore(TASK_QUERY, api_key=api_key)
    k = k or RAG_K

    vistos: set[str] = set()
    recuperados: List[Document] = []
    fallos: List[Exception] = []

    for consulta in consultas:
        try:
            docs = vs.similarity_search(consulta, k=k)
        except Exception as exc:
            fallos.append(exc)
            continue
        for doc in docs:
            clave = str(doc.metadata.get("doc_id") or doc.metadata.get("ruta"))
            if clave in vistos:
                continue
            vistos.add(clave)
            doc.metadata["consulta"] = consulta
            recuperados.append(doc)

    if fallos and len(fallos) == len(consultas):
        raise RuntimeError(
            f"Fallaron las {len(consultas)} consultas al corpus. "
            f"Ultimo error: {type(fallos[-1]).__name__}: {fallos[-1]}"
        )

    return recuperados


def format_context(docs: List[Document]) -> str:
    """Formatea los documentos con su procedencia para inyectarlos en el prompt."""
    if not docs:
        return ""
    bloques = []
    for doc in docs:
        categoria = doc.metadata.get("categoria", "")
        bloques.append(
            f"[FUENTE: {_ruta(doc)} | CATEGORIA: {categoria}]\n{doc.page_content.strip()}"
        )
    return "\n\n---\n\n".join(bloques)


def sources_from_docs(docs: List[Document]) -> List[SourceRef]:
    """Fuentes unicas recuperadas, para contrastar con las que cite el modelo."""
    vistas: set[str] = set()
    fuentes: List[SourceRef] = []
    for doc in docs:
        ruta = _ruta(doc)
        if ruta in vistas:
            continue
        vistas.add(ruta)
        fuentes.append(
            SourceRef(
                documento=ruta,
                uso=f"Recuperado para: {doc.metadata.get('consulta', 'consulta no registrada')}",
            )
        )
    return fuentes


def _normaliza(referencia: str) -> str:
    return referencia.strip().replace("\\", "/").lstrip("./").lower()


def fuentes_no_recuperadas(citadas: List[SourceRef], docs: List[Document]) -> List[str]:
    """Fuentes citadas en el documento que no estaban entre lo recuperado.

    Contrasta lo que afirma el modelo con lo que el corpus devolvio de verdad:
    una cita que no aparezca aqui es una referencia inventada, y conviene decirlo
    en la interfaz en lugar de darla por buena.
    """
    disponibles: set[str] = set()
    for doc in docs:
        ruta = _normaliza(_ruta(doc))
        disponibles.add(ruta)
        disponibles.add(PurePosixPath(ruta).name)

    return [
        c.documento
        for c in citadas
        if _normaliza(c.documento) not in disponibles
        and PurePosixPath(_normaliza(c.documento)).name not in disponibles
    ]
