"""Esquemas Pydantic de 101_SpecLab.

Toda la salida del modelo pasa por estas clases: son el contrato estructural
del PRD y del documento tecnico (rubrica 3) y la base de la gestion de errores
de validacion (rubrica 4).
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Conversacion de clarificacion
# ---------------------------------------------------------------------------
class ClarifyTurn(BaseModel):
    """Salida de un turno del asistente en cualquiera de las dos fases.

    La fase de producto aclara que se quiere construir; la fase tecnica recoge
    preferencias y restricciones tecnologicas. El esquema es el mismo: cambia el
    prompt que lo rellena.
    """

    mensaje: str = Field(
        description=(
            "Respuesta que se mostrara en el chat. Reconoce brevemente lo que ya se "
            "sabe y formula UNA SOLA pregunta nueva, nunca repetida."
        )
    )
    hechos_detectados: List[str] = Field(
        default_factory=list,
        description=(
            "Informacion nueva que se deduce del ultimo mensaje del usuario, "
            "redactada de forma breve y autocontenida. En la fase tecnica son "
            "preferencias o restricciones tecnologicas."
        ),
    )
    huecos_pendientes: List[str] = Field(
        default_factory=list,
        description="Aspectos de la fase actual que siguen sin definirse.",
    )
    listo_para_generar: bool = Field(
        default=False,
        description=(
            "True solo si ya hay informacion suficiente para generar el documento de "
            "esta fase: el PRD en la fase de producto, el documento tecnico en la "
            "fase tecnica."
        ),
    )


# ---------------------------------------------------------------------------
# PRD
# ---------------------------------------------------------------------------
class UseCase(BaseModel):
    id: str = Field(description="Identificador con formato UC-01, UC-02, ...")
    nombre: str = Field(description="Nombre corto del caso de uso.")
    actor: str = Field(description="Actor principal que lo ejecuta.")
    descripcion: str = Field(description="Descripcion breve, una o dos frases.")

    @field_validator("id")
    @classmethod
    def _normaliza_id(cls, v: str) -> str:
        v = v.strip().upper().replace(" ", "-")
        if not v.startswith("UC-"):
            raise ValueError("el id de un caso de uso debe tener el formato UC-01")
        return v


class UserStory(BaseModel):
    id: str = Field(description="Identificador con formato US-01, US-02, ...")
    titulo: str = Field(description="Titulo corto de la historia.")
    caso_uso_id: str = Field(
        description="Id del caso de uso al que pertenece. Debe existir en casos_uso."
    )
    como: str = Field(description="Tipo de usuario. Completa 'Como ...'.")
    quiero: str = Field(description="Accion o capacidad. Completa 'quiero ...'.")
    para: str = Field(description="Beneficio esperado. Completa 'para ...'.")
    criterios_aceptacion: List[str] = Field(
        min_length=1,
        description="Criterios de aceptacion verificables, uno por elemento.",
    )

    @field_validator("id")
    @classmethod
    def _normaliza_id(cls, v: str) -> str:
        v = v.strip().upper().replace(" ", "-")
        if not v.startswith("US-"):
            raise ValueError("el id de una historia debe tener el formato US-01")
        return v

    @field_validator("caso_uso_id")
    @classmethod
    def _normaliza_uc(cls, v: str) -> str:
        return v.strip().upper().replace(" ", "-")

    @property
    def enunciado(self) -> str:
        return f"Como {self.como}, quiero {self.quiero}, para {self.para}."


class PRD(BaseModel):
    """Documento de requisitos del producto."""

    titulo_producto: str = Field(description="Nombre del producto software.")
    introduccion: str = Field(
        description="Descripcion breve de la aplicacion, su finalidad y sus destinatarios."
    )
    objetivos: List[str] = Field(
        min_length=1, description="Resultados que se pretende conseguir."
    )
    casos_uso: List[UseCase] = Field(
        min_length=1,
        description="Conjunto reducido de casos de uso, sin flujos detallados.",
    )
    historias_usuario: List[UserStory] = Field(
        min_length=1, description="Historias de usuario asociadas a los casos de uso."
    )
    cuestiones_pendientes: List[str] = Field(
        default_factory=list,
        description=(
            "Aspectos que siguen sin definir. No deben presentarse como decisiones "
            "confirmadas en el resto del documento."
        ),
    )

    @model_validator(mode="after")
    def _trazabilidad(self) -> "PRD":
        """Cada historia debe apuntar a un caso de uso existente.

        Es la comprobacion que garantiza la trazabilidad UC <-> US exigida en el
        enunciado y la que se conserva en la exportacion a CSV.
        """
        validos = {uc.id for uc in self.casos_uso}
        huerfanas = [
            f"{us.id} -> {us.caso_uso_id}"
            for us in self.historias_usuario
            if us.caso_uso_id not in validos
        ]
        if huerfanas:
            raise ValueError(
                "historias con caso_uso_id inexistente: "
                + ", ".join(huerfanas)
                + ". Los ids validos son: "
                + ", ".join(sorted(validos))
            )
        return self


# ---------------------------------------------------------------------------
# Seleccion tecnologica y consultas al RAG
# ---------------------------------------------------------------------------
class TechSelection(BaseModel):
    """Tecnologias acordadas y consultas que deben lanzarse contra el corpus."""

    confirmadas: List[str] = Field(
        default_factory=list,
        description="Tecnologias que la persona usuaria ha decidido explicitamente.",
    )
    propuestas: List[str] = Field(
        default_factory=list,
        description="Tecnologias que el asistente propone pero no estan confirmadas.",
    )
    restricciones: List[str] = Field(
        default_factory=list,
        description="Restricciones tecnicas, de equipo, de coste o de despliegue.",
    )
    consultas_rag: List[str] = Field(
        default_factory=list,
        description=(
            "Consultas en lenguaje natural para buscar en el corpus tecnico: una por "
            "tecnologia relevante y al menos una sobre su integracion conjunta."
        ),
    )

    def todas_las_tecnologias(self) -> List[str]:
        vistas: List[str] = []
        for t in [*self.confirmadas, *self.propuestas]:
            if t.lower() not in {v.lower() for v in vistas}:
                vistas.append(t)
        return vistas


# ---------------------------------------------------------------------------
# Documento tecnico
# ---------------------------------------------------------------------------
class Technology(BaseModel):
    nombre: str = Field(description="Nombre de la tecnologia.")
    categoria: str = Field(
        description="Categoria: lenguaje, backend, frontend, base de datos, infraestructura, ..."
    )
    rol: str = Field(description="Funcion que cumple dentro del producto.")
    justificacion: str = Field(
        description="Motivo de la eleccion, apoyado en el corpus cuando sea posible."
    )
    estado: Literal["confirmada", "propuesta", "pendiente"] = Field(
        description=(
            "'confirmada' si la decidio la persona usuaria; 'propuesta' si la sugiere "
            "el asistente; 'pendiente' si el producto necesita una pieza de este tipo "
            "pero todavia no se ha elegido cual."
        )
    )


class SourceRef(BaseModel):
    documento: str = Field(
        description=(
            "Ruta del documento del corpus utilizado, tal cual aparece en la etiqueta "
            "FUENTE, con su carpeta incluida (por ejemplo 03_frontend/react.md)."
        )
    )
    uso: str = Field(
        description=(
            "Para que se ha utilizado esta fuente en el documento: que decision o "
            "recomendacion concreta respalda."
        )
    )

    def etiqueta(self) -> str:
        return f"{self.documento} — {self.uso}"


class TechDoc(BaseModel):
    """Documento tecnico: tecnologias propuestas y criterios de desarrollo."""

    titulo: str = Field(description="Titulo del documento tecnico.")
    contexto: str = Field(
        description="Contexto del producto, derivado del PRD, en pocas frases."
    )
    restricciones: List[str] = Field(
        default_factory=list, description="Restricciones aplicables al desarrollo."
    )
    tecnologias: List[Technology] = Field(
        min_length=1, description="Tecnologias seleccionadas con su rol y justificacion."
    )
    organizacion_integracion: str = Field(
        description=(
            "Como se organizan los componentes del producto y como se integran entre "
            "si: capas o servicios, responsabilidades y via de comunicacion."
        )
    )
    criterios_desarrollo: List[str] = Field(
        min_length=1,
        description="Reglas y recomendaciones de desarrollo aplicables al producto.",
    )
    fuentes: List[SourceRef] = Field(
        default_factory=list,
        description=(
            "Documentos del corpus efectivamente utilizados. No inventar fuentes: "
            "solo las que aparecen en el contexto recuperado."
        ),
    )
    cuestiones_pendientes: List[str] = Field(
        default_factory=list, description="Decisiones tecnicas aun sin cerrar."
    )
    cobertura_corpus: str = Field(
        description=(
            "Nota explicita sobre si el corpus contenia informacion suficiente y, si no, "
            "que falto."
        )
    )
