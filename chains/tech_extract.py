"""Extraccion de la seleccion tecnologica y de las consultas al RAG (rubrica 6).

Este paso es el que hace que la recuperacion sea *selectiva*: a partir del PRD y
de lo dicho en la conversacion decide que tecnologias importan y formula las
consultas concretas que se lanzaran contra el corpus. Sin este paso el RAG se
usaria a ciegas en cada mensaje, que es justo lo que el enunciado prohibe.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from chains._common import invoke_structured
from models.schemas import PRD, TechSelection

SISTEMA = """Analizas una conversacion sobre un producto software y extraes su perfil
tecnologico. Respondes en espanol.

Reglas:
- 'confirmadas': solo tecnologias que la persona usuaria haya pedido o aceptado
  explicitamente.
- 'propuestas': tecnologias razonables para este producto que aun nadie ha confirmado.
  Si no hay ninguna preferencia expresada, propon una pila minima y coherente.
- 'restricciones': limites de equipo, coste, despliegue, rendimiento o normativa.
- 'consultas_rag': una consulta breve por cada tecnologia relevante (nombre mas el
  aspecto que interesa: uso, buenas practicas, limitaciones) y al menos una consulta
  sobre la integracion conjunta de la pila. Entre 3 y 7 consultas en total.
"""

TAREA = """PRD actual (vacio si aun no existe):
{prd_actual}

Preferencias y restricciones recogidas en la fase tecnica:
{preferencias}

Extrae el perfil tecnologico y las consultas al corpus.

Errores de validacion del intento anterior: {errores_previos}
"""

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SISTEMA),
        MessagesPlaceholder("history"),
        ("human", TAREA),
    ]
)


def extract_tech_selection(
    history: List[Tuple[str, str]],
    prd_actual: Optional[PRD] = None,
    preferencias: str = "",
    llm: Any = None,
) -> Tuple[TechSelection | None, str | None]:
    actual = (
        prd_actual.model_dump_json(indent=2) if prd_actual else "(todavia no existe)"
    )
    resultado, error = invoke_structured(
        PROMPT,
        TechSelection,
        {
            "history": history,
            "prd_actual": actual,
            "preferencias": preferencias or "(no se han expresado preferencias)",
        },
        llm=llm,
        temperature=0.0,
    )
    return resultado, error  # type: ignore[return-value]
