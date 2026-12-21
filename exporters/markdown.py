"""Serializacion de los documentos a Markdown (rubrica 7)."""

from __future__ import annotations

from datetime import date

from models.schemas import PRD, TechDoc


def _lista(items, vacio: str = "_Sin elementos registrados._") -> str:
    if not items:
        return vacio
    return "\n".join(f"- {i}" for i in items)


def prd_to_markdown(prd: PRD) -> str:
    lineas: list[str] = [
        f"# PRD - {prd.titulo_producto}",
        "",
        f"_Generado por 101_SpecLab el {date.today().isoformat()}_",
        "",
        "## 1. Introduccion",
        "",
        prd.introduccion,
        "",
        "## 2. Objetivos de la aplicacion",
        "",
        _lista(prd.objetivos),
        "",
        "## 3. Casos de uso",
        "",
        "| ID | Nombre | Actor | Descripcion |",
        "| --- | --- | --- | --- |",
    ]

    for uc in prd.casos_uso:
        lineas.append(
            f"| {uc.id} | {uc.nombre} | {uc.actor} | {uc.descripcion.replace('|', '/')} |"
        )

    lineas += ["", "## 4. Historias de usuario", ""]

    for us in prd.historias_usuario:
        lineas += [
            f"### {us.id} - {us.titulo}",
            "",
            f"**Caso de uso asociado:** {us.caso_uso_id}",
            "",
            f"> {us.enunciado}",
            "",
            "**Criterios de aceptacion**",
            "",
            _lista(us.criterios_aceptacion),
            "",
        ]

    lineas += [
        "## 5. Cuestiones pendientes",
        "",
        _lista(prd.cuestiones_pendientes, "_No quedan cuestiones abiertas._"),
        "",
    ]

    return "\n".join(lineas)


def techdoc_to_markdown(doc: TechDoc) -> str:
    lineas: list[str] = [
        f"# {doc.titulo}",
        "",
        f"_Generado por 101_SpecLab el {date.today().isoformat()}_",
        "",
        "## 1. Contexto del producto",
        "",
        doc.contexto,
        "",
        "## 2. Restricciones",
        "",
        _lista(doc.restricciones, "_No se han registrado restricciones._"),
        "",
        "## 3. Tecnologias seleccionadas",
        "",
        "| Tecnologia | Categoria | Rol | Estado |",
        "| --- | --- | --- | --- |",
    ]

    for t in doc.tecnologias:
        lineas.append(
            f"| {t.nombre} | {t.categoria} | {t.rol.replace('|', '/')} | {t.estado} |"
        )

    lineas += ["", "### Justificacion", ""]
    for t in doc.tecnologias:
        lineas.append(f"- **{t.nombre}** ({t.estado}): {t.justificacion}")

    lineas += [
        "",
        "## 4. Organizacion e integracion de los componentes",
        "",
        doc.organizacion_integracion,
        "",
        "## 5. Criterios de desarrollo",
        "",
        _lista(doc.criterios_desarrollo),
        "",
        "## 6. Decisiones pendientes",
        "",
        _lista(doc.cuestiones_pendientes, "_No quedan cuestiones abiertas._"),
        "",
        "## 7. Fuentes del corpus utilizadas",
        "",
    ]

    if doc.fuentes:
        lineas += ["| Documento | Uso |", "| --- | --- |"]
        for f in doc.fuentes:
            lineas.append(f"| {f.documento} | {f.uso.replace('|', '/')} |")
    else:
        lineas.append("_No se utilizo ningun documento del corpus._")

    lineas += ["", "## 8. Cobertura del corpus", "", doc.cobertura_corpus, ""]

    return "\n".join(lineas)
