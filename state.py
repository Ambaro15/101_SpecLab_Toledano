"""Gestion del estado de la sesion (rubricas 1, 2 y 4).

Un solo hilo de conversacion, con dos fases controladas por la aplicacion:
"producto" (que se quiere construir) y "tecnica" (con que se va a construir).

Aqui se conserva el historial, lo ya confirmado en cada fase, la ultima version
valida de cada documento y el ultimo error de validacion. Ninguna generacion
fallida sobrescribe una version valida, y toda correccion posterior marca como
pendiente el documento al que afecta.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import streamlit as st

from chains.clarify import FASE_PRODUCTO, FASE_TECNICA

VALORES_INICIALES: Dict[str, Any] = {
    "messages": [],              # [{"role": ..., "content": ..., "fase": ...}]
    "fase": FASE_PRODUCTO,
    "facts": [],                 # hechos confirmados del producto
    "preferencias_tecnicas": [],  # preferencias y restricciones tecnologicas
    "gaps": [],                  # aspectos sin definir en la fase actual
    "listo_para_generar": False,
    "prd": None,                 # ultima version VALIDA del PRD
    "techdoc": None,             # ultima version VALIDA del documento tecnico
    "prd_pendiente": False,      # hay conversacion nueva sin recoger en el PRD
    "techdoc_pendiente": False,  # el doc tecnico no refleja el PRD o las preferencias
    "tech_selection": None,
    "rag_debug": [],             # documentos recuperados en la ultima generacion
    "rag_queries": [],
    "fuentes_inventadas": [],    # fuentes citadas que el corpus no devolvio
    "errors": [],                # [{"doc": str, "mensaje": str}]
}


def init_state() -> None:
    for clave, valor in VALORES_INICIALES.items():
        if clave not in st.session_state:
            st.session_state[clave] = list(valor) if isinstance(valor, list) else valor


def reset_state() -> None:
    for clave in list(VALORES_INICIALES):
        st.session_state.pop(clave, None)
    init_state()


# ---------------------------------------------------------------------------
# Fases
# ---------------------------------------------------------------------------
def fase_actual() -> str:
    return st.session_state.fase


def en_fase_tecnica() -> bool:
    return st.session_state.fase == FASE_TECNICA


def cambiar_fase(fase: str) -> None:
    """Cambia de fase y reinicia los huecos, que son propios de cada fase."""
    if fase != st.session_state.fase:
        st.session_state.fase = fase
        st.session_state.gaps = []
        st.session_state.listo_para_generar = False


# ---------------------------------------------------------------------------
# Historial
# ---------------------------------------------------------------------------
def add_message(role: str, content: str) -> None:
    st.session_state.messages.append(
        {"role": role, "content": content, "fase": st.session_state.fase}
    )


def history_for_chain(limite: int = 40) -> List[Tuple[str, str]]:
    """Historial en el formato que consume MessagesPlaceholder."""
    mapa = {"user": "human", "assistant": "ai"}
    recientes = st.session_state.messages[-limite:]
    return [(mapa[m["role"]], m["content"]) for m in recientes]


# ---------------------------------------------------------------------------
# Memoria de lo confirmado: evita preguntas repetidas (rubrica 1)
# ---------------------------------------------------------------------------
def _dedup(destino: List[str], nuevos: List[str]) -> None:
    vistos = {x.strip().lower() for x in destino}
    for item in nuevos:
        limpio = item.strip()
        if limpio and limpio.lower() not in vistos:
            destino.append(limpio)
            vistos.add(limpio.lower())


def register_facts(hechos: List[str], huecos: List[str]) -> None:
    """Guarda lo detectado en la memoria de la fase actual."""
    destino = (
        st.session_state.preferencias_tecnicas
        if en_fase_tecnica()
        else st.session_state.facts
    )
    _dedup(destino, hechos)

    # Un hueco que ya se ha resuelto deja de ser hueco.
    conocido = " ".join(destino).lower()
    st.session_state.gaps = [g for g in huecos if g.strip().lower() not in conocido]


def knowledge_summary() -> str:
    """Resumen de la fase actual, para inyectar en el prompt de conversacion."""
    if en_fase_tecnica():
        confirmado = st.session_state.preferencias_tecnicas or [
            "(todavia no hay preferencias tecnicas)"
        ]
        titulo = "PREFERENCIAS Y RESTRICCIONES YA CONFIRMADAS (no vuelvas a preguntarlas):"
    else:
        confirmado = st.session_state.facts or ["(todavia no hay hechos confirmados)"]
        titulo = "HECHOS YA CONFIRMADOS (no vuelvas a preguntar por ellos):"

    huecos = st.session_state.gaps or ["(ninguno registrado)"]
    return "\n".join(
        [titulo, *(f"- {h}" for h in confirmado), "", "AUN SIN DEFINIR:", *(f"- {g}" for g in huecos)]
    )


def preferencias_texto() -> str:
    """Preferencias tecnicas en texto plano, para las cadenas de generacion."""
    if not st.session_state.preferencias_tecnicas:
        return ""
    return "\n".join(f"- {p}" for p in st.session_state.preferencias_tecnicas)


# ---------------------------------------------------------------------------
# Documentos, pendientes y errores de validacion (rubricas 2 y 4)
# ---------------------------------------------------------------------------
def guardar_documento(clave: str, documento: Any) -> None:
    """Sustituye la version valida solo si la nueva lo es.

    Guardar el PRD deja obsoleto el documento tecnico, que se construye a partir
    de el: se marca como pendiente en lugar de dejarlo pasar por bueno.
    """
    if documento is None:
        return

    st.session_state[clave] = documento
    st.session_state.errors = [e for e in st.session_state.errors if e["doc"] != clave]

    if clave == "prd":
        st.session_state.prd_pendiente = False
        if st.session_state.techdoc is not None:
            st.session_state.techdoc_pendiente = True
    elif clave == "techdoc":
        st.session_state.techdoc_pendiente = False


def marcar_pendientes_por_conversacion() -> None:
    """Tras un turno nuevo, los documentos ya generados dejan de estar al dia."""
    if st.session_state.prd is not None:
        st.session_state.prd_pendiente = True
    if st.session_state.techdoc is not None:
        st.session_state.techdoc_pendiente = True


def esta_pendiente(clave: str) -> bool:
    return bool(st.session_state.get(f"{clave}_pendiente", False))


def registrar_fuentes_inventadas(fuentes: List[str]) -> None:
    """Guarda las fuentes citadas que no estaban entre lo recuperado del corpus."""
    st.session_state.fuentes_inventadas = list(fuentes)


def registrar_error(clave: str, mensaje: str) -> None:
    st.session_state.errors = [e for e in st.session_state.errors if e["doc"] != clave]
    st.session_state.errors.append({"doc": clave, "mensaje": mensaje})


def error_de(clave: str) -> str | None:
    for e in st.session_state.errors:
        if e["doc"] == clave:
            return e["mensaje"]
    return None
