"""Prueba de humo sin consumo de API.

Verifica, con embeddings deterministas falsos, que funcionan:
- los esquemas Pydantic y su validacion de trazabilidad UC <-> US,
- la serializacion a Markdown de los dos documentos,
- la exportacion a CSV para Jira,
- la indexacion del corpus en ChromaDB con procedencia,
- la recuperacion selectiva y el formateo del contexto.

No prueba las llamadas al modelo: para eso hace falta credencial.

Uso:
    python -m tests.smoke_test
"""

from __future__ import annotations

import csv
import io
import shutil
import sys
import tempfile
from pathlib import Path

from langchain_core.embeddings import DeterministicFakeEmbedding
from pydantic import ValidationError

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from exporters.jira_csv import stories_to_csv  # noqa: E402
from exporters.markdown import prd_to_markdown, techdoc_to_markdown  # noqa: E402
from models.schemas import (  # noqa: E402
    PRD,
    SourceRef,
    TechDoc,
    Technology,
    UseCase,
    UserStory,
)

ok = 0
fallos: list[str] = []


def comprobar(nombre: str, condicion: bool, detalle: str = "") -> None:
    global ok
    if condicion:
        ok += 1
        print(f"  OK   {nombre}")
    else:
        fallos.append(f"{nombre}: {detalle}")
        print(f"  FALLO {nombre} {detalle}")


def prd_de_ejemplo() -> PRD:
    return PRD(
        titulo_producto="Portal de compraventa de pisos",
        introduccion="Marketplace que conecta a particulares que venden vivienda con compradores.",
        objetivos=["Reducir el tiempo de publicacion", "Centralizar las ofertas recibidas"],
        casos_uso=[
            UseCase(
                id="UC-01",
                nombre="Publicar vivienda",
                actor="Vendedor particular",
                descripcion="El vendedor publica un anuncio con fotos y precio.",
            ),
            UseCase(
                id="UC-02",
                nombre="Enviar oferta",
                actor="Comprador",
                descripcion="El comprador envia una oferta economica sobre un anuncio.",
            ),
        ],
        historias_usuario=[
            UserStory(
                id="US-01",
                titulo="Alta de anuncio",
                caso_uso_id="UC-01",
                como="vendedor particular",
                quiero="publicar mi vivienda con fotos y precio",
                para="recibir ofertas sin intermediarios",
                criterios_aceptacion=[
                    "El anuncio exige al menos una foto y un precio.",
                    "El anuncio queda visible en el listado tras guardarlo.",
                ],
            ),
            UserStory(
                id="US-02",
                titulo="Envio de oferta",
                caso_uso_id="UC-02",
                como="comprador",
                quiero="enviar una oferta economica",
                para="negociar directamente con el vendedor",
                criterios_aceptacion=["La oferta no puede ser negativa ni vacia."],
            ),
        ],
        cuestiones_pendientes=["Modelo de monetizacion sin decidir"],
    )


def techdoc_de_ejemplo() -> TechDoc:
    return TechDoc(
        titulo="Documento tecnico - Portal de compraventa de pisos",
        contexto="Marketplace web con backend de API y frontend desacoplado.",
        restricciones=["Equipo de dos personas", "Presupuesto de infraestructura reducido"],
        tecnologias=[
            Technology(
                nombre="FastAPI",
                categoria="backend",
                rol="API REST del marketplace",
                justificacion="Validacion con Pydantic y documentacion automatica.",
                estado="confirmada",
            ),
            Technology(
                nombre="PostgreSQL",
                categoria="base de datos",
                rol="Persistencia de anuncios y ofertas",
                justificacion="Integridad referencial entre anuncios y ofertas.",
                estado="propuesta",
            ),
            Technology(
                nombre="ORM (SQLAlchemy o SQLModel)",
                categoria="acceso a datos",
                rol="Modelado y consulta de la base de datos",
                justificacion="Hace falta una capa de acceso, pero no se ha elegido cual.",
                estado="pendiente",
            ),
        ],
        organizacion_integracion=(
            "API REST en FastAPI que expone anuncios y ofertas; el frontend consume esa "
            "API y la persistencia queda aislada tras una capa de repositorios."
        ),
        criterios_desarrollo=["Migraciones con Alembic", "Pruebas de endpoints con TestClient"],
        fuentes=[
            SourceRef(
                documento="02_backend/fastapi.md",
                uso="Respalda la eleccion de FastAPI y sus criterios de desarrollo.",
            )
        ],
        cuestiones_pendientes=["Proveedor de alojamiento sin decidir"],
        cobertura_corpus="El corpus cubre FastAPI y PostgreSQL; no hay material sobre pagos.",
    )


print("1. Esquemas Pydantic")
prd = prd_de_ejemplo()
comprobar("PRD valido", prd.titulo_producto.startswith("Portal"))
comprobar(
    "enunciado de la historia",
    prd.historias_usuario[0].enunciado.startswith("Como vendedor particular, quiero"),
)

try:
    PRD(
        titulo_producto="X",
        introduccion="X",
        objetivos=["X"],
        casos_uso=[UseCase(id="UC-01", nombre="A", actor="B", descripcion="C")],
        historias_usuario=[
            UserStory(
                id="US-09",
                titulo="Huerfana",
                caso_uso_id="UC-99",
                como="a",
                quiero="b",
                para="c",
                criterios_aceptacion=["d"],
            )
        ],
    )
    comprobar("validador de trazabilidad", False, "no rechazo una historia huerfana")
except ValidationError as exc:
    comprobar("validador de trazabilidad", "UC-99" in str(exc))

try:
    UseCase(id="CU-1", nombre="A", actor="B", descripcion="C")
    comprobar("formato de id de caso de uso", False, "acepto 'CU-1'")
except ValidationError:
    comprobar("formato de id de caso de uso", True)

comprobar(
    "estado 'pendiente' admitido en las tecnologias",
    [t.estado for t in techdoc_de_ejemplo().tecnologias].count("pendiente") == 1,
)
try:
    Technology(nombre="X", categoria="y", rol="z", justificacion="w", estado="quiza")
    comprobar("estados de tecnologia acotados", False, "acepto 'quiza'")
except ValidationError:
    comprobar("estados de tecnologia acotados", True)

print("\n2. Serializacion a Markdown")
md_prd = prd_to_markdown(prd)
comprobar("tabla de casos de uso en el PRD", "| UC-01 |" in md_prd)
comprobar("historias en el PRD", "### US-02 - Envio de oferta" in md_prd)
md_tech = techdoc_to_markdown(techdoc_de_ejemplo())
comprobar(
    "fuentes citadas con su ruta completa",
    "| 02_backend/fastapi.md | Respalda" in md_tech,
)
comprobar(
    "organizacion e integracion en el documento tecnico",
    "## 4. Organizacion e integracion de los componentes" in md_tech,
)

print("\n3. Exportacion CSV para Jira")
csv_txt = stories_to_csv(prd)
filas = list(csv.DictReader(io.StringIO(csv_txt)))
comprobar("filas del CSV (2 epicas + 2 historias)", len(filas) == 4, f"son {len(filas)}")
comprobar(
    "tipos de issue",
    [f["Issue Type"] for f in filas] == ["Epic", "Epic", "Story", "Story"],
    str([f["Issue Type"] for f in filas]),
)
comprobar("ids conservados en el CSV", {f["Issue Id"] for f in filas} == {"UC-01", "UC-02", "US-01", "US-02"})
comprobar(
    "enlace historia -> epica",
    [f["Parent Id"] for f in filas if f["Issue Type"] == "Story"] == ["UC-01", "UC-02"],
)
comprobar(
    "criterios de aceptacion exportados",
    all(f["Acceptance Criteria"] for f in filas if f["Issue Type"] == "Story"),
)
comprobar(
    "salto de linea preservado en los criterios",
    "\n" in [f for f in filas if f["Issue Id"] == "US-01"][0]["Acceptance Criteria"],
)

# El mapeo de campos vive en un unico sitio: el documento que se entrega.
from exporters.jira_csv import COLUMNAS, RUTA_MAPEO, mapeo_jira  # noqa: E402

mapeo = mapeo_jira()
comprobar("el mapeo se lee del documento entregado", RUTA_MAPEO.is_file(), str(RUTA_MAPEO))
comprobar(
    "el mapeo documenta todas las columnas del CSV",
    all(f"`{columna}`" in mapeo for columna in COLUMNAS),
    str([c for c in COLUMNAS if f"`{c}`" not in mapeo]),
)
comprobar("el mapeo incluye los pasos de importacion", "## Pasos de la importacion" in mapeo)

print("\n4. Indexacion y recuperacion (embeddings falsos, sin API)")
import rag.ingest as ingest  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="speclab_chroma_"))
vacio = Path(tempfile.mkdtemp(prefix="speclab_vacio_"))
ingest.CHROMA_DIR = tmp
ingest.BATCH_SIZE = 2  # lotes pequenos para comprobar el troceado del indexado

task_types: list[str | None] = []


def _embeddings_falsos(task_type=None, api_key=None):
    task_types.append(task_type)
    return DeterministicFakeEmbedding(size=256)


ingest.get_embeddings = _embeddings_falsos

try:
    # Sin indice, consultar debe fallar a gritos y no devolver una lista vacia.
    from rag.retrieve import retrieve_for_queries  # noqa: E402

    ingest.CHROMA_DIR = vacio
    try:
        retrieve_for_queries(["cualquier cosa"])
        comprobar("error claro si no hay indice", False, "no lanzo IndiceNoDisponible")
    except ingest.IndiceNoDisponible:
        comprobar("error claro si no hay indice", True)
    ingest.CHROMA_DIR = tmp

    avances: list[tuple[int, int]] = []
    stats = ingest.build_index(reset=True, progreso=lambda h, t: avances.append((h, t)))
    comprobar("corpus indexado", stats["documentos"] > 0, str(stats))
    comprobar("varias categorias detectadas", stats["categorias"] >= 5, str(stats))
    comprobar(
        "un documento por fichero, sin fragmentar",
        stats["documentos"] == stats["ficheros"] == len(ingest.load_corpus()),
        str(stats),
    )
    comprobar(
        "indexado por lotes con progreso",
        len(avances) > 1 and avances[-1] == (stats["documentos"], stats["documentos"]),
        f"{len(avances)} lotes, ultimo {avances[-1] if avances else None}",
    )
    comprobar(
        "task_type RETRIEVAL_DOCUMENT al indexar",
        "RETRIEVAL_DOCUMENT" in task_types,
        str(task_types),
    )

    documentos = ingest.load_corpus()
    metadatos = documentos[0].metadata
    comprobar(
        "procedencia en los metadatos",
        {"source", "ruta", "categoria", "doc_id"} <= set(metadatos),
        str(sorted(metadatos)),
    )
    comprobar(
        "el Markdown se carga interpretado, sin sintaxis literal",
        not documentos[0].page_content.lstrip().startswith("#"),
        documentos[0].page_content[:60],
    )

    from rag.retrieve import format_context, fuentes_no_recuperadas  # noqa: E402

    task_types.clear()
    docs = retrieve_for_queries(["FastAPI criterios de desarrollo", "PostgreSQL indices"], k=3)
    comprobar("recuperacion con varias consultas", len(docs) > 0, f"{len(docs)} fragmentos")
    comprobar(
        "task_type RETRIEVAL_QUERY al consultar",
        task_types == ["RETRIEVAL_QUERY"],
        str(task_types),
    )
    contexto = format_context(docs)
    comprobar("contexto etiquetado con la fuente", "[FUENTE:" in contexto)
    etiqueta = contexto.split("]", 1)[0] + "]"
    comprobar("la fuente incluye la carpeta del corpus", "/" in etiqueta, etiqueta)

    # Contraste de lo que citaria el modelo frente a lo realmente recuperado.
    real = docs[0].metadata["doc_id"]
    citadas = [
        SourceRef(documento=real, uso="recuperada de verdad"),
        SourceRef(documento="99_inventado/no_existe.md", uso="referencia inventada"),
    ]
    comprobar(
        "detecta las fuentes citadas que no se recuperaron",
        fuentes_no_recuperadas(citadas, docs) == ["99_inventado/no_existe.md"],
        str(fuentes_no_recuperadas(citadas, docs)),
    )
    comprobar(
        "no marca como inventada una cita abreviada al nombre del fichero",
        fuentes_no_recuperadas([SourceRef(documento=Path(real).name, uso="x")], docs) == [],
    )

    repetido = ingest.build_index(reset=False)
    comprobar(
        "reindexar no duplica",
        ingest.index_stats()["documentos"] == repetido["documentos"],
        str(ingest.index_stats()),
    )
finally:
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(vacio, ignore_errors=True)

print("\n5. Plantillas de prompt (sin llamar al modelo)")
from chains.clarify import PROMPT_PRODUCTO, PROMPT_TECNICA  # noqa: E402
from chains.prd import PROMPT as PROMPT_PRD  # noqa: E402
from chains.tech_extract import PROMPT as PROMPT_TECH  # noqa: E402
from chains.techdoc import PROMPT as PROMPT_TECHDOC  # noqa: E402

historial = [("human", "quiero una app de compraventa de pisos"), ("ai", "quien la usara?")]

plantillas = {
    "conversacion producto": (
        PROMPT_PRODUCTO,
        {"entrada": "x", "history": historial, "conocimiento": "y", "errores_previos": "-"},
    ),
    "conversacion tecnica": (
        PROMPT_TECNICA,
        {
            "entrada": "x",
            "history": historial,
            "conocimiento": "y",
            "prd_resumen": "z",
            "errores_previos": "-",
        },
    ),
    "prd": (
        PROMPT_PRD,
        {
            "history": historial,
            "conocimiento": "y",
            "prd_actual": "-",
            "instruccion": "z",
            "errores_previos": "-",
        },
    ),
    "tech_extract": (
        PROMPT_TECH,
        {
            "history": historial,
            "prd_actual": "-",
            "preferencias": "-",
            "errores_previos": "-",
        },
    ),
    "techdoc": (
        PROMPT_TECHDOC,
        {
            "prd_markdown": "-",
            "preferencias": "-",
            "confirmadas": "FastAPI",
            "propuestas": "-",
            "restricciones": "-",
            "contexto_rag": "-",
            "techdoc_actual": "-",
            "instruccion": "z",
            "errores_previos": "-",
        },
    ),
}

for nombre, (plantilla, payload) in plantillas.items():
    try:
        mensajes = plantilla.invoke(payload).to_messages()
        comprobar(f"plantilla {nombre}", len(mensajes) >= 2, f"{len(mensajes)} mensajes")
    except Exception as exc:
        comprobar(f"plantilla {nombre}", False, f"{type(exc).__name__}: {exc}")

print("\n6. Credenciales y seleccion de modelo")
import config  # noqa: E402

comprobar(
    "clave de la interfaz por delante del entorno",
    config.resolver_api_key("clave-de-la-interfaz") == "clave-de-la-interfaz",
)
try:
    import os as _os

    previas = {k: _os.environ.pop(k, None) for k in ("GOOGLE_API_KEY", "OPENAI_API_KEY")}
    try:
        config.resolver_api_key(None)
        comprobar("error claro si no hay clave", False, "no lanzo CredencialAusente")
    except config.CredencialAusente:
        comprobar("error claro si no hay clave", True)
finally:
    for k, v in previas.items():
        if v is not None:
            _os.environ[k] = v

comprobar(
    "la clave no se escribe en el entorno",
    _os.environ.get("GOOGLE_API_KEY") != "clave-de-la-interfaz",
)
comprobar(
    "el modelo configurado encabeza el selector",
    config.MODELOS and config.MODELOS[0] == config.LLM_MODEL,
    str(config.MODELOS),
)
comprobar("sin modelos repetidos", len(config.MODELOS) == len(set(config.MODELOS)))
comprobar("falta_credencial acepta la clave de la interfaz", config.falta_credencial("x") is None)

print(f"\n{ok} comprobaciones correctas, {len(fallos)} fallos")
if fallos:
    for f in fallos:
        print(f" - {f}")
    sys.exit(1)
print("Prueba de humo superada.")
