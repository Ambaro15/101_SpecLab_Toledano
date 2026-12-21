"""101_SpecLab - Asistente para definir productos de software.

Un unico asistente y un unico hilo de conversacion, con dos fases que controla
este codigo Python (sin LangGraph ni agentes autonomos):

    FASE PRODUCTO
    1. Conversacion de aclaracion         -> chains/clarify.py      (sin RAG)
    2. Generacion y revision del PRD      -> chains/prd.py          (sin RAG)

    FASE TECNICA
    3. Conversacion de preferencias       -> chains/clarify.py      (sin RAG)
    4. Perfil tecnologico y consultas     -> chains/tech_extract.py
    5. Recuperacion selectiva del corpus  -> rag/retrieve.py         (AQUI el RAG)
    6. Documento tecnico                  -> chains/techdoc.py

    7. Descargas Markdown y CSV opcional  -> exporters/
"""

from __future__ import annotations

# Streamlit Community Cloud arranca con un sqlite3 anterior al 3.35 que exige
# Chroma, asi que se sustituye el modulo por el que trae pysqlite3-binary. Tiene
# que ocurrir ANTES de importar nada que arrastre chromadb (rag.ingest lo hace a
# traves de langchain_chroma). En local no hace falta: pysqlite3-binary solo
# publica ruedas para Linux y el sqlite3 del sistema ya es suficiente.
import sys

try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ModuleNotFoundError:
    pass

import streamlit as st

from chains.clarify import FASE_PRODUCTO, FASE_TECNICA, clarify_turn
from chains.prd import generate_prd
from chains.tech_extract import extract_tech_selection
from chains.techdoc import generate_techdoc
from config import (
    LLM_TEMPERATURE,
    MODELOS,
    CredencialAusente,
    describe_config,
    falta_credencial,
    get_llm,
)
from exporters.jira_csv import csv_bytes, mapeo_jira
from exporters.markdown import prd_to_markdown, techdoc_to_markdown
from rag.ingest import IndiceNoDisponible, build_index, index_stats
from rag.retrieve import format_context, fuentes_no_recuperadas, retrieve_for_queries
from state import (
    add_message,
    cambiar_fase,
    en_fase_tecnica,
    error_de,
    esta_pendiente,
    guardar_documento,
    history_for_chain,
    init_state,
    knowledge_summary,
    marcar_pendientes_por_conversacion,
    preferencias_texto,
    register_facts,
    registrar_error,
    registrar_fuentes_inventadas,
    reset_state,
)

st.set_page_config(page_title="101_SpecLab", page_icon=":material/description:", layout="wide")

init_state()

BIENVENIDA = (
    "Soy **101_SpecLab**. Cuentame que aplicacion quieres construir, aunque la idea "
    "este a medio cocer. Te hare preguntas para concretarla y despues generaremos el "
    "PRD y el documento tecnico."
)


# ---------------------------------------------------------------------------
# Barra lateral: configuracion, corpus y depuracion
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Modelo")

    api_key = st.text_input(
        "Clave de API",
        type="password",
        help=(
            "Se usa solo durante esta sesion y no se guarda en ningun sitio. "
            "Si la dejas vacia, se usa la del entorno o la de Secrets. "
            "Clave gratuita en aistudio.google.com/apikey"
        ),
    ).strip()

    modelo = st.selectbox("Modelo de chat", MODELOS, index=0)
    temperatura = st.slider("Temperatura", 0.0, 1.0, LLM_TEMPERATURE, 0.1)

    falta = falta_credencial(api_key)
    if falta:
        st.error(
            f"Introduce una clave arriba, o define `{falta}` en `.env` (local) o en "
            "**Secrets** (Streamlit Cloud)."
        )
    elif api_key:
        st.success("Usando la clave introducida en esta sesion.")

    with st.expander("Detalles de configuracion"):
        for clave, valor in describe_config(modelo).items():
            st.caption(f"**{clave}:** {valor}")

    st.divider()
    st.header("Corpus tecnico")

    documentos = index_stats(api_key)["documentos"]
    st.metric("Documentos indexados", documentos)
    st.caption("Cada Markdown se indexa completo, sin fragmentar.")
    if documentos == 0:
        st.warning("El indice esta vacio: indexa el corpus antes de generar el documento tecnico.")

    def _indexar(reset: bool) -> None:
        barra = st.progress(0.0, text="Preparando el corpus...")

        def _avance(hechos: int, total: int) -> None:
            barra.progress(
                hechos / total if total else 1.0,
                text=f"Indexando documentos: {hechos}/{total}",
            )

        try:
            stats = build_index(reset=reset, progreso=_avance, api_key=api_key)
            barra.empty()
            st.success(
                f"{stats['documentos']} documentos de {stats['categorias']} categorias."
            )
        except Exception as exc:
            barra.empty()
            st.error(f"Error al indexar: {exc}")

    col_a, col_b = st.columns(2)
    if col_a.button("Indexar", width="stretch"):
        _indexar(reset=False)
    if col_b.button("Reindexar", width="stretch", help="Borra la coleccion y vuelve a indexar"):
        _indexar(reset=True)

    st.divider()
    st.header("Trazas del RAG")
    if st.session_state.rag_queries:
        st.caption("Consultas de la ultima generacion:")
        for q in st.session_state.rag_queries:
            st.caption(f"- {q}")
    if st.session_state.rag_debug:
        with st.expander(f"Documentos recuperados ({len(st.session_state.rag_debug)})"):
            for doc in st.session_state.rag_debug:
                st.markdown(
                    f"**{doc.metadata.get('source')}**  \n"
                    f"`{doc.metadata.get('categoria')}` · {len(doc.page_content)} caracteres"
                )
                st.caption(doc.page_content[:400] + ("..." if len(doc.page_content) > 400 else ""))
    else:
        st.caption("Todavia no se ha consultado el corpus.")

    st.divider()
    if st.button("Reiniciar sesion", type="secondary", width="stretch"):
        reset_state()
        st.rerun()


# ---------------------------------------------------------------------------
# Modelo de la sesion: se construye una vez por ejecucion, con la clave elegida
# ---------------------------------------------------------------------------
llm = None
error_llm: str | None = None
try:
    llm = get_llm(api_key or None, modelo, temperatura)
except CredencialAusente as exc:
    error_llm = str(exc)
except Exception as exc:  # modelo inexistente, proveedor mal configurado...
    error_llm = f"No se pudo inicializar el modelo: {exc}"


# ---------------------------------------------------------------------------
# Cabecera y estado del hilo
# ---------------------------------------------------------------------------
st.title("101_SpecLab")
st.caption("De una idea vaga a un PRD y un documento tecnico, en un unico hilo de conversacion.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Fase", "Tecnica" if en_fase_tecnica() else "Producto")
c2.metric("Hechos del producto", len(st.session_state.facts))
c3.metric("Preferencias tecnicas", len(st.session_state.preferencias_tecnicas))
c4.metric(
    "Documentos",
    f"{int(st.session_state.prd is not None) + int(st.session_state.techdoc is not None)} / 2",
)

fase_col, aviso_col = st.columns([1, 2])
with fase_col:
    nueva_fase = st.radio(
        "Fase de la conversacion",
        [FASE_PRODUCTO, FASE_TECNICA],
        index=1 if en_fase_tecnica() else 0,
        format_func=lambda f: (
            "Producto: que se quiere construir"
            if f == FASE_PRODUCTO
            else "Tecnica: con que se va a construir"
        ),
        horizontal=False,
    )
    if nueva_fase != st.session_state.fase:
        cambiar_fase(nueva_fase)
        st.rerun()

with aviso_col:
    if st.session_state.listo_para_generar:
        objetivo = "el documento tecnico" if en_fase_tecnica() else "el PRD"
        st.success(f"Hay informacion suficiente para generar {objetivo}.")
    if st.session_state.facts or st.session_state.preferencias_tecnicas or st.session_state.gaps:
        with st.expander("Estado del conocimiento de la fase actual"):
            st.markdown(knowledge_summary())


# ---------------------------------------------------------------------------
# Conversacion
# ---------------------------------------------------------------------------
st.subheader("Conversacion")

if error_llm:
    st.error(error_llm)

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(BIENVENIDA)

for mensaje in st.session_state.messages:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])


# ---------------------------------------------------------------------------
# Acciones de generacion
# ---------------------------------------------------------------------------
st.subheader("Generacion de documentos")

b1, b2 = st.columns(2)
pulsado_prd = b1.button(
    "Generar / actualizar PRD",
    width="stretch",
    type="primary",
    disabled=llm is None or not st.session_state.messages,
    help="Usa la conversacion y los hechos confirmados. No consulta el corpus.",
)
pulsado_tech = b2.button(
    "Generar / actualizar documento tecnico",
    width="stretch",
    disabled=llm is None or st.session_state.prd is None,
    help="Consulta el corpus tecnico mediante RAG antes de redactar.",
)

if st.session_state.prd is None:
    st.caption("El documento tecnico se elabora a partir del PRD: generalo primero.")


def _ejecutar_prd() -> None:
    with st.spinner("Redactando el PRD..."):
        prd, error = generate_prd(
            history=history_for_chain(),
            conocimiento=knowledge_summary(),
            prd_actual=st.session_state.prd,
            llm=llm,
        )
    if prd is not None:
        primera_vez = st.session_state.prd is None
        guardar_documento("prd", prd)
        # Con el PRD cerrado, la conversacion pasa a recoger preferencias tecnicas.
        if primera_vez:
            cambiar_fase(FASE_TECNICA)
    else:
        registrar_error("prd", error or "error desconocido")


def _ejecutar_techdoc() -> None:
    prd = st.session_state.prd
    preferencias = preferencias_texto()

    # Paso 1: que tecnologias importan y que hay que buscar en el corpus.
    with st.spinner("Analizando el perfil tecnologico..."):
        seleccion, error = extract_tech_selection(
            history_for_chain(), prd, preferencias=preferencias, llm=llm
        )
    if seleccion is None:
        registrar_error("techdoc", f"no se pudo extraer el perfil tecnologico: {error}")
        return
    st.session_state.tech_selection = seleccion

    # Paso 2: recuperacion selectiva. Es el UNICO punto donde se consulta el RAG.
    consultas = seleccion.consultas_rag or seleccion.todas_las_tecnologias()
    try:
        with st.spinner(f"Consultando el corpus ({len(consultas)} consultas)..."):
            docs = retrieve_for_queries(consultas, api_key=api_key)
    except IndiceNoDisponible as exc:
        registrar_error("techdoc", str(exc))
        return
    except Exception as exc:
        registrar_error("techdoc", f"fallo la consulta al corpus: {exc}")
        return
    st.session_state.rag_queries = consultas
    st.session_state.rag_debug = docs

    # Paso 3: redaccion con el contexto recuperado.
    with st.spinner("Redactando el documento tecnico..."):
        techdoc, error = generate_techdoc(
            prd=prd,
            seleccion=seleccion,
            contexto_rag=format_context(docs),
            preferencias=preferencias,
            techdoc_actual=st.session_state.techdoc,
            llm=llm,
        )
    if techdoc is not None:
        guardar_documento("techdoc", techdoc)
        # Paso 4: contrastar las fuentes citadas con las realmente recuperadas.
        registrar_fuentes_inventadas(fuentes_no_recuperadas(techdoc.fuentes, docs))
    else:
        registrar_error("techdoc", error or "error desconocido")


# Las metricas y el selector de fase se pintan antes que estos botones, asi que
# tras generar hay que volver a ejecutar el script para que reflejen el cambio.
if pulsado_prd:
    _ejecutar_prd()
    st.rerun()
if pulsado_tech:
    _ejecutar_techdoc()
    st.rerun()


# ---------------------------------------------------------------------------
# Documentos y descargas
# ---------------------------------------------------------------------------
def _avisos(clave: str, etiqueta: str, accion: str) -> None:
    mensaje = error_de(clave)
    if mensaje:
        st.error(
            f"La ultima generacion de {etiqueta} no paso la validacion y se ha "
            "descartado. Se conserva la version valida anterior.\n\n"
            f"```\n{mensaje}\n```"
        )
    if esta_pendiente(clave):
        st.warning(
            f"Pendiente de actualizar: {etiqueta} no refleja los ultimos cambios. "
            f"Pulsa «{accion}» para regenerarlo."
        )


col_prd, col_tech = st.columns(2)

with col_prd:
    st.subheader("PRD")
    _avisos("prd", "el PRD", "Generar / actualizar PRD")
    if st.session_state.prd is not None:
        md_prd = prd_to_markdown(st.session_state.prd)
        st.download_button(
            "Descargar PRD (Markdown)",
            data=md_prd.encode("utf-8"),
            file_name="PRD.md",
            mime="text/markdown",
            icon=":material/download:",
            width="stretch",
        )
        if st.session_state.prd.historias_usuario:
            st.download_button(
                "Descargar historias (CSV para Jira)",
                data=csv_bytes(st.session_state.prd),
                file_name="historias_usuario.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
                help="Ampliacion opcional. El mapeo de campos esta en docs/mapeo_jira.md",
            )
        with st.container(height=420, border=True):
            st.markdown(md_prd)
    else:
        st.info("Sin PRD todavia.")

with col_tech:
    st.subheader("Documento tecnico")
    _avisos("techdoc", "el documento tecnico", "Generar / actualizar documento tecnico")
    if st.session_state.fuentes_inventadas:
        st.warning(
            "Estas fuentes citadas no estaban entre los documentos recuperados del "
            "corpus, asi que no deberias darlas por buenas: "
            + ", ".join(f"`{f}`" for f in st.session_state.fuentes_inventadas)
        )
    if st.session_state.techdoc is not None:
        md_tech = techdoc_to_markdown(st.session_state.techdoc)
        st.download_button(
            "Descargar documento tecnico (Markdown)",
            data=md_tech.encode("utf-8"),
            file_name="docu_tech.md",
            mime="text/markdown",
            icon=":material/download:",
            width="stretch",
        )
        with st.container(height=420, border=True):
            st.markdown(md_tech)
    else:
        st.info("Sin documento tecnico todavia.")

with st.expander("Mapeo de campos para Jira (ampliacion opcional)"):
    st.markdown(mapeo_jira())


# ---------------------------------------------------------------------------
# Entrada del chat (al final: Streamlit la fija abajo)
# ---------------------------------------------------------------------------
marcador = (
    "Indica tus preferencias tecnicas o responde a la pregunta..."
    if en_fase_tecnica()
    else "Describe tu idea, responde a las preguntas o pide una correccion..."
)
entrada = st.chat_input(marcador, disabled=llm is None)

if entrada:
    add_message("user", entrada)
    resumen_prd = (
        prd_to_markdown(st.session_state.prd) if st.session_state.prd else ""
    )
    with st.spinner("Pensando..."):
        turno, error = clarify_turn(
            entrada=entrada,
            history=history_for_chain()[:-1],
            conocimiento=knowledge_summary(),
            fase=st.session_state.fase,
            prd_resumen=resumen_prd,
            llm=llm,
        )
    if turno is not None:
        register_facts(turno.hechos_detectados, turno.huecos_pendientes)
        st.session_state.listo_para_generar = turno.listo_para_generar
        add_message("assistant", turno.mensaje)
        # Lo hablado despues de generar un documento lo deja desactualizado.
        marcar_pendientes_por_conversacion()
    else:
        add_message(
            "assistant",
            "No he podido procesar ese turno y no he modificado nada del estado "
            f"anterior. Detalle tecnico:\n\n```\n{error}\n```",
        )
    st.rerun()
