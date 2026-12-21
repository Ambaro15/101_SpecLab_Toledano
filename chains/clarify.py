"""Cadenas de conversacion (rubrica 1).

Hay dos fases, controladas por el codigo Python, no por el modelo:

- "producto": aclara que se quiere construir. Alimenta el PRD.
- "tecnica":  recoge preferencias y restricciones tecnologicas. Alimenta el
              documento tecnico.

Ninguna de las dos consulta el RAG: el enunciado es explicito en que la
conversacion y el PRD no requieren recuperacion documental.
"""

from __future__ import annotations

from typing import Any, List, Tuple

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from chains._common import invoke_structured
from models.schemas import ClarifyTurn

FASE_PRODUCTO = "producto"
FASE_TECNICA = "tecnica"

_COMUN = """Eres 101_SpecLab, un asistente que ayuda a definir productos de software.
Hablas espanol de Espana, de forma directa y breve.

Reglas de la conversacion:
- Formula UNA SOLA pregunta concreta por turno, la mas bloqueante.
- Parte de lo ya confirmado. Nunca preguntes algo que ya este confirmado.
- Cuando ayude a decidir, ofrece dos o tres opciones etiquetadas A, B, C.
- No inventes decisiones. Si algo no se ha dicho, va a huecos_pendientes.
"""

SISTEMA_PRODUCTO = (
    _COMUN
    + """
Estas en la FASE DE PRODUCTO.
- Aclara usuarios y actores, finalidad, problema que resuelve, funcionalidades
  principales, datos que maneja y restricciones de negocio, por ese orden.
- No propongas tecnologias ni hables de arquitectura todavia.
- No redactes el PRD: solo conversas.
- Cuando haya informacion suficiente, dilo en el mensaje e indica que puede
  pulsar «Generar / actualizar PRD». Pon listo_para_generar en true.

Estado del conocimiento sobre el producto:
{conocimiento}
"""
)

SISTEMA_TECNICA = (
    _COMUN
    + """
Estas en la FASE TECNICA. El PRD ya esta definido.
- Recoge preferencias y restricciones: tecnologias obligatorias o descartadas,
  lenguajes, frameworks, base de datos, despliegue, integraciones, seguridad,
  volumen de datos y experiencia del equipo.
- No consultes documentacion ni propongas una pila completa todavia: preguntas.
- No redactes el documento tecnico: solo conversas.
- Cuando haya informacion suficiente, dilo en el mensaje e indica que puede
  pulsar «Generar / actualizar documento tecnico». Pon listo_para_generar en true.

PRD ya acordado:
{prd_resumen}

Preferencias tecnicas recogidas hasta ahora:
{conocimiento}
"""
)

TAREA = """Ultimo mensaje de la persona usuaria:
{entrada}

Genera el turno de respuesta.

Errores de validacion del intento anterior: {errores_previos}
"""


def _prompt(sistema: str) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [("system", sistema), MessagesPlaceholder("history"), ("human", TAREA)]
    )


PROMPT_PRODUCTO = _prompt(SISTEMA_PRODUCTO)
PROMPT_TECNICA = _prompt(SISTEMA_TECNICA)


def clarify_turn(
    entrada: str,
    history: List[Tuple[str, str]],
    conocimiento: str,
    fase: str = FASE_PRODUCTO,
    prd_resumen: str = "",
    llm: Any = None,
) -> Tuple[ClarifyTurn | None, str | None]:
    """Ejecuta la cadena de la fase indicada. La fase la decide la aplicacion."""
    payload = {"entrada": entrada, "history": history, "conocimiento": conocimiento}

    if fase == FASE_TECNICA:
        prompt = PROMPT_TECNICA
        payload["prd_resumen"] = prd_resumen or "(no disponible)"
    else:
        prompt = PROMPT_PRODUCTO

    resultado, error = invoke_structured(
        prompt, ClarifyTurn, payload, llm=llm, temperature=0.3
    )
    return resultado, error  # type: ignore[return-value]
