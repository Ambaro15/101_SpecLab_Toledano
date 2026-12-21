# Mapeo de campos para la importacion en Jira

Fichero: `historias_usuario.csv` (UTF-8 con BOM, separador `,`), descargado desde
la aplicacion con el boton **Descargar historias (CSV para Jira)**.

Ruta en Jira: **Settings > System > External System Import > CSV**.

| Columna del CSV | Campo de Jira | Notas |
| --- | --- | --- |
| `Issue Type` | Issue Type | `Epic` para los casos de uso, `Story` para las historias |
| `Issue Id` | Issue Id | Identificador del PRD (`UC-01`, `US-01`); conserva la trazabilidad |
| `Parent Id` | Parent Id (Epic Link) | Id del caso de uso al que pertenece la historia |
| `Summary` | Summary | Id mas titulo, para localizar la historia desde el PRD |
| `Description` | Description | Enunciado "Como..., quiero..., para..." y criterios en formato wiki |
| `Acceptance Criteria` | Campo personalizado de texto multilinea | Si no existe, crearlo o dejarlo sin mapear (los criterios siguen en Description) |
| `Labels` | Labels | Separador `;` configurado en el paso 3 del asistente de importacion |

## Pasos de la importacion

1. Crear o elegir el proyecto destino (tipo Scrum o Kanban con epicas habilitadas).
2. Subir el CSV y seleccionar el proyecto.
3. En el mapeo de campos, aplicar la tabla anterior y marcar `Map field value` solo
   en `Issue Type`.
4. Validar la previsualizacion: deben aparecer las epicas y, debajo, sus historias.
5. Ejecutar la importacion y guardar la captura del resumen.

## Evidencia de la entrega

- `docs/historias_usuario.csv`: ultimo CSV exportado por la aplicacion.
- `docs/evidencia_importacion_jira.png`: captura del resumen de importacion.

> Pendiente de adjuntar antes de la entrega si se opta por la ampliacion opcional.
