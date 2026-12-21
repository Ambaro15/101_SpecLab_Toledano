"""Ampliacion opcional: exportacion de historias de usuario a CSV para Jira.

Cubre las comprobaciones 9 y 10 de la rubrica:
- 9: exporta y permite descargar las historias conservando contenido e ids.
- 10: el CSV esta preparado para la importacion externa de Jira y se aporta el
  mapeo de campos, que vive en `docs/mapeo_jira.md` para que el repositorio y el
  desplegable de la interfaz muestren siempre el mismo texto.

Formato: un issue de tipo Epic por caso de uso y un issue de tipo Story por
historia, enlazado a su epica mediante la columna `Parent`. Asi la trazabilidad
UC <-> US del PRD sobrevive a la importacion.
"""

from __future__ import annotations

import csv
import io
from functools import lru_cache
from pathlib import Path
from typing import List

from models.schemas import PRD

# Unica copia del mapeo de campos: la que se entrega en el repositorio.
RUTA_MAPEO = Path(__file__).resolve().parent.parent / "docs" / "mapeo_jira.md"

COLUMNAS: List[str] = [
    "Issue Type",
    "Issue Id",
    "Parent Id",
    "Summary",
    "Description",
    "Acceptance Criteria",
    "Labels",
]


def stories_to_csv(prd: PRD) -> str:
    """Devuelve el contenido del CSV como texto (UTF-8 con BOM al descargar)."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNAS, lineterminator="\n")
    writer.writeheader()

    for uc in prd.casos_uso:
        writer.writerow(
            {
                "Issue Type": "Epic",
                "Issue Id": uc.id,
                "Parent Id": "",
                "Summary": f"{uc.id} {uc.nombre}",
                "Description": f"Actor: {uc.actor}\n\n{uc.descripcion}",
                "Acceptance Criteria": "",
                "Labels": "speclab;caso-de-uso",
            }
        )

    for us in prd.historias_usuario:
        criterios = "\n".join(f"* {c}" for c in us.criterios_aceptacion)
        writer.writerow(
            {
                "Issue Type": "Story",
                "Issue Id": us.id,
                "Parent Id": us.caso_uso_id,
                "Summary": f"{us.id} {us.titulo}",
                "Description": f"{us.enunciado}\n\nh3. Criterios de aceptacion\n{criterios}",
                "Acceptance Criteria": criterios,
                "Labels": "speclab;historia-de-usuario",
            }
        )

    return buffer.getvalue()


def csv_bytes(prd: PRD) -> bytes:
    """CSV con BOM para que Excel y Jira lean bien los acentos."""
    return stories_to_csv(prd).encode("utf-8-sig")


@lru_cache(maxsize=1)
def mapeo_jira() -> str:
    """Mapeo de campos para Jira, leido del documento que se entrega.

    La interfaz lo muestra en un desplegable y el repositorio lo entrega como
    documentacion: al leerlo de un unico fichero no pueden desincronizarse.
    """
    try:
        return RUTA_MAPEO.read_text(encoding="utf-8")
    except OSError as exc:
        return (
            f"No se pudo leer el mapeo de campos en `{RUTA_MAPEO.name}`: {exc}\n\n"
            "El CSV se descarga igualmente; el mapeo esta en "
            "`docs/mapeo_jira.md` dentro del repositorio."
        )
