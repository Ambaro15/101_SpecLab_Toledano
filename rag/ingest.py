"""Carga e indexacion del corpus tecnico (rubrica 5).

Cada Markdown se indexa como UN documento completo, sin fragmentacion ni
solapamiento, tal como exige el enunciado de la practica. La carga usa
Unstructured, que interpreta el Markdown: el texto indexado no conserva la
sintaxis literal del fichero.

Se conserva la procedencia de cada documento (fichero, ruta y categoria) para
poder identificar la fuente utilizada.

Uso desde la linea de comandos:
    python -m rag.ingest            # indexa lo que haya en corpus/
    python -m rag.ingest --reset    # borra la coleccion y vuelve a indexar
"""

from __future__ import annotations

import argparse
import hashlib
import os
from getpass import getpass
from pathlib import Path
from typing import Callable, Dict, List

from langchain_chroma import Chroma
from langchain_community.document_loaders import UnstructuredMarkdownLoader
from langchain_core.documents import Document

from config import (
    BATCH_SIZE,
    CHROMA_DIR,
    COLLECTION_NAME,
    CORPUS_DIR,
    TASK_DOCUMENT,
    TASK_QUERY,
    get_embeddings,
)


class IndiceNoDisponible(RuntimeError):
    """El indice vectorial no existe todavia."""


def indice_existe() -> bool:
    """True si el indexador ya ha creado la base de datos local."""
    return (CHROMA_DIR / "chroma.sqlite3").is_file()


def get_vectorstore(
    task_type: str = TASK_QUERY,
    crear_si_falta: bool = False,
    api_key: str | None = None,
) -> Chroma:
    """Abre la coleccion persistente.

    Por defecto NO la crea: si el indice no existe, es preferible fallar con un
    mensaje claro a devolver una coleccion vacia en silencio, porque entonces el
    documento tecnico se generaria sin contexto y sin que nadie se entere.
    """
    if not crear_si_falta and not indice_existe():
        raise IndiceNoDisponible(
            "El indice vectorial no existe. Indexa el corpus antes de consultarlo: "
            "pulsa 'Indexar' en la barra lateral o ejecuta 'python -m rag.ingest'."
        )

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(task_type, api_key),
        persist_directory=str(CHROMA_DIR),
        create_collection_if_not_exists=crear_si_falta,
    )


def load_corpus(corpus_dir: Path | None = None) -> List[Document]:
    """Devuelve un Document por cada Markdown del corpus, sin trocear."""
    directorio = Path(corpus_dir or CORPUS_DIR)
    if not directorio.exists():
        raise FileNotFoundError(
            f"No existe el directorio del corpus: {directorio}. "
            "Copia ahi los documentos Markdown proporcionados por el profesorado."
        )

    documentos: List[Document] = []
    for ruta in sorted(directorio.rglob("*.md")):
        cargados = UnstructuredMarkdownLoader(str(ruta), mode="single").load()
        texto = "\n\n".join(d.page_content.strip() for d in cargados if d.page_content)
        if not texto.strip():
            continue

        relativa = ruta.relative_to(directorio)
        categoria = relativa.parent.name if relativa.parent != Path(".") else "general"
        documentos.append(
            Document(
                page_content=texto,
                metadata={
                    "source": ruta.name,
                    "ruta": str(relativa),
                    "categoria": categoria,
                    "doc_id": relativa.as_posix(),
                },
            )
        )

    return documentos


def _id_estable(doc: Document) -> str:
    semilla = f"{doc.metadata.get('doc_id')}|{doc.page_content}"
    return hashlib.sha1(semilla.encode("utf-8")).hexdigest()


def build_index(
    reset: bool = False,
    corpus_dir: Path | None = None,
    progreso: Callable[[int, int], None] | None = None,
    api_key: str | None = None,
) -> Dict[str, int]:
    """Indexa el corpus. Devuelve estadisticas para mostrar en la interfaz.

    Se indexa en lotes: una sola peticion con el corpus entero puede superar el
    tamano maximo admitido o agotar el limite de ratio del proveedor.
    `progreso` recibe (documentos_indexados, total) despues de cada lote.
    """
    documentos = load_corpus(corpus_dir)
    vs = get_vectorstore(TASK_DOCUMENT, crear_si_falta=True, api_key=api_key)

    if reset:
        try:
            vs.delete_collection()
        except Exception:
            pass
        vs = get_vectorstore(TASK_DOCUMENT, crear_si_falta=True, api_key=api_key)

    total = len(documentos)
    for inicio in range(0, total, BATCH_SIZE):
        lote = documentos[inicio : inicio + BATCH_SIZE]
        # Ids deterministas: reindexar no duplica documentos.
        vs.add_documents(lote, ids=[_id_estable(d) for d in lote])
        if progreso:
            progreso(min(inicio + BATCH_SIZE, total), total)

    categorias = {d.metadata["categoria"] for d in documentos}
    return {
        "documentos": total,
        "ficheros": total,
        "categorias": len(categorias),
    }


def index_stats(api_key: str | None = None) -> Dict[str, int]:
    """Numero de documentos ya presentes en la coleccion (0 si no hay indice)."""
    try:
        vs = get_vectorstore(TASK_QUERY, api_key=api_key)
        return {"documentos": vs._collection.count()}
    except Exception:
        return {"documentos": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Indexa el corpus tecnico en ChromaDB.")
    parser.add_argument("--reset", action="store_true", help="borra la coleccion antes")
    parser.add_argument("--corpus", default=None, help="directorio alternativo del corpus")
    args = parser.parse_args()

    def _log(hechos: int, total: int) -> None:
        print(f"Indexados: {hechos}/{total}")

    # Sin clave en el entorno, se pide por consola sin mostrarla en pantalla.
    clave = os.getenv("GOOGLE_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    if not clave:
        clave = getpass("Introduce tu clave de API (entrada oculta): ").strip()
    if not clave:
        raise SystemExit("La clave no puede estar vacia. No se ha modificado la base.")

    stats = build_index(
        reset=args.reset, corpus_dir=args.corpus, progreso=_log, api_key=clave
    )
    print(
        f"Indexados {stats['documentos']} documentos de {stats['categorias']} categorias "
        f"en la coleccion '{COLLECTION_NAME}' ({CHROMA_DIR})."
    )
