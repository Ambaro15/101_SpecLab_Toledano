"""Cadena de generacion y revision del PRD (rubricas 2 y 3).

Sin RAG. Si ya existe un PRD, la cadena recibe su version actual y la
instruccion de correccion, de modo que una revision no destruye el trabajo
anterior.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from chains._common import invoke_structured
from models.schemas import PRD

SISTEMA = """Eres un analista de producto que redacta documentos de requisitos (PRD)
en espanol, concisos y verificables.

Reglas:
- Usa unicamente la informacion de la conversacion y de los hechos confirmados.
  No inventes usuarios, metricas ni funcionalidades que nadie ha mencionado.
- Entre 3 y 6 casos de uso, con ids UC-01, UC-02, ...
- Entre 4 y 10 historias de usuario, con ids US-01, US-02, ...
- El campo caso_uso_id de cada historia DEBE ser el id de un caso de uso que exista
  en la lista casos_uso de este mismo documento.
- Cada historia incluye criterios de aceptacion verificables (dos o tres).
- Todo lo que siga sin definir va en cuestiones_pendientes, nunca redactado como
  decision confirmada.
- Si revisas un PRD existente, conserva ids, textos y criterios que no esten
  afectados por la correccion solicitada.
"""

TAREA = """Hechos confirmados y huecos:
{conocimiento}

Version actual del PRD (vacio si es la primera generacion):
{prd_actual}

Instruccion para este paso:
{instruccion}

Errores de validacion del intento anterior: {errores_previos}
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SISTEMA),
        MessagesPlaceholder("history"),
        ("human", TAREA),
    ]
)


def generate_prd(
    history: List[Tuple[str, str]],
    conocimiento: str,
    prd_actual: Optional[PRD] = None,
    instruccion: str = "",
    llm: Any = None,
) -> Tuple[PRD | None, str | None]:
    if not instruccion:
        instruccion = (
            "Revisa el PRD aplicando la ultima peticion de la persona usuaria."
            if prd_actual
            else "Genera la primera version completa del PRD."
        )

    actual = (
        prd_actual.model_dump_json(indent=2) if prd_actual else "(todavia no existe)"
    )

    resultado, error = invoke_structured(
        PROMPT,
        PRD,
        {
            "history": history,
            "conocimiento": conocimiento,
            "prd_actual": actual,
            "instruccion": instruccion,
        },
        llm=llm,
    )
    return resultado, error  # type: ignore[return-value]
