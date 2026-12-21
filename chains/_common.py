"""Utilidades compartidas por las cadenas.

`invoke_structured` concentra la gestion de errores de validacion (rubrica 4):
ejecuta la cadena, y si Pydantic rechaza la salida reintenta devolviendo al
modelo el mensaje de error exacto. Si agota los reintentos devuelve
(None, mensaje_de_error) y quien llama conserva la ultima version valida.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple, Type

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, ValidationError

from config import get_llm

SIN_ERRORES = "(ninguno: es el primer intento)"


def invoke_structured(
    prompt: ChatPromptTemplate,
    schema: Type[BaseModel],
    payload: Dict[str, Any],
    llm: Any = None,
    reintentos: int = 2,
    temperature: float | None = None,
) -> Tuple[BaseModel | None, str | None]:
    """Devuelve (objeto_validado, None) o (None, mensaje_de_error).

    `llm` lo construye la aplicacion con la clave y el modelo elegidos en la
    interfaz. Si no se pasa, se usa la configuracion del entorno.
    """
    if llm is None:
        llm = get_llm(temperature=temperature)
    cadena = prompt | llm.with_structured_output(schema)

    errores_previos = SIN_ERRORES
    ultimo_error = "error desconocido"

    for intento in range(reintentos + 1):
        datos = dict(payload)
        datos["errores_previos"] = errores_previos
        try:
            resultado = cadena.invoke(datos)
            if resultado is None:
                raise ValueError("el modelo no devolvio ninguna estructura")
            return resultado, None
        except ValidationError as exc:
            ultimo_error = _resume_validation_error(exc)
        except Exception as exc:  # errores de parseo, de red o del proveedor
            ultimo_error = f"{type(exc).__name__}: {exc}"

        errores_previos = (
            f"El intento {intento + 1} fue rechazado por la validacion. "
            f"Corrige exactamente esto y vuelve a generar el documento completo:\n"
            f"{ultimo_error}"
        )

    return None, ultimo_error


def _resume_validation_error(exc: ValidationError) -> str:
    lineas = []
    for err in exc.errors()[:8]:
        ruta = ".".join(str(p) for p in err.get("loc", ())) or "(raiz)"
        lineas.append(f"- campo '{ruta}': {err.get('msg')}")
    return "\n".join(lineas)
