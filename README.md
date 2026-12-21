# 101_SpecLab - Asistente para definir productos de software

Unidad 6, Laboratorio 3. Asistente conversacional que transforma una descripcion
inicial, posiblemente vaga, de un producto software en dos documentos:

- un **PRD** (documento de requisitos del producto),
- un **documento tecnico** con las tecnologias propuestas y los criterios de
  desarrollo, elaborado con informacion recuperada de un corpus tecnico mediante
  RAG.

Un unico asistente, un unico hilo de conversacion por sesion. El flujo lo
controla el codigo Python: **no se usan LangGraph ni agentes autonomos**.

---

## 1. Arquitectura

```
lab_3_Toledano/
  app.py                  Interfaz Streamlit y orquestacion del flujo
  config.py               Configuracion, fabricas de LLM y de embeddings
  state.py                Historial, hechos conocidos y ultima version valida
  models/schemas.py       Esquemas Pydantic (PRD, TechDoc, TechSelection...)
  chains/
    _common.py            invoke_structured: salida estructurada + reintentos
    clarify.py            Conversacion de clarificacion (sin RAG)
    prd.py                Generacion y revision del PRD (sin RAG)
    tech_extract.py       Perfil tecnologico y consultas al corpus
    techdoc.py            Documento tecnico (con contexto recuperado)
  rag/
    ingest.py             Carga del corpus, troceado, embeddings y ChromaDB
    retrieve.py           Recuperacion selectiva y formateo del contexto
  exporters/
    markdown.py           PRD y documento tecnico a Markdown
    jira_csv.py           Ampliacion opcional: CSV de historias para Jira
  corpus/                 Documentos Markdown del corpus tecnico
  docs/mapeo_jira.md      Mapeo de campos para la importacion en Jira
  tests/smoke_test.py     Prueba de humo sin consumo de API
  tools/list_models.py    Lista los modelos disponibles para tu clave
```

### Flujo de ejecucion

Un unico hilo con **dos fases**, que controla la aplicacion en Python, no el
modelo. La fase vive en `state.py` y determina que prompt de conversacion se usa.

**Fase de producto** — que se quiere construir:

1. **Conversacion** (`chains/clarify.py`, `PROMPT_PRODUCTO`). Una sola pregunta
   por turno. Cada turno devuelve, de forma estructurada, el mensaje para el
   chat, los hechos nuevos detectados y los huecos pendientes. Los hechos se
   acumulan en `state.py`, de modo que el asistente no vuelve a preguntar lo que
   ya sabe.
2. **PRD** (`chains/prd.py`). Se genera a partir del historial y de los hechos
   confirmados. Si ya existe un PRD, la cadena recibe su version actual y aplica
   la correccion solicitada conservando ids y contenido no afectado. Al cerrar
   el primer PRD, la conversacion pasa automaticamente a la fase tecnica.

**Fase tecnica** — con que se va a construir:

3. **Conversacion** (`chains/clarify.py`, `PROMPT_TECNICA`). Pregunta por
   tecnologias obligatorias o descartadas, despliegue, integraciones, datos,
   seguridad y experiencia del equipo. Lo recogido se guarda en
   `preferencias_tecnicas`.
4. **Perfil tecnologico** (`chains/tech_extract.py`). Separa tecnologias
   confirmadas de propuestas y formula las consultas concretas que se lanzaran
   contra el corpus.
5. **Recuperacion** (`rag/retrieve.py`). **Unico punto donde se consulta el
   RAG.** Una busqueda por consulta, deduplicacion y formateo del contexto con
   la procedencia de cada documento. Cada fragmento se etiqueta con la ruta
   completa dentro del corpus (`[FUENTE: 03_frontend/react.md | CATEGORIA: ...]`),
   porque con 46 documentos en 10 carpetas el nombre del fichero no basta para
   identificar el origen.
6. **Documento tecnico** (`chains/techdoc.py`). Redacta con el PRD, las
   preferencias expresadas y el contexto recuperado; indica para que se ha usado
   cada fuente, describe la organizacion e integracion de los componentes y
   declara la cobertura del corpus. Cada tecnologia queda marcada como
   `confirmada` (la decidio la persona usuaria), `propuesta` (la sugiere el
   asistente) o `pendiente` (hace falta una pieza de ese tipo pero aun no se ha
   elegido cual).
   Despues de generarlo, `fuentes_no_recuperadas()` contrasta las fuentes que
   cita el documento con las que el corpus devolvio de verdad y avisa en la
   interfaz de cualquier referencia inventada.
7. **Descargas** (`exporters/`). Markdown de ambos documentos y, opcionalmente,
   CSV de historias para Jira. Son funciones deterministas: no vuelven a llamar
   al modelo.

### Documentos pendientes de actualizar

Toda conversacion posterior a la generacion de un documento lo marca como
pendiente, y regenerar el PRD marca como pendiente el documento tecnico, que se
deriva de el. La interfaz lo avisa en el panel correspondiente en lugar de dar
por buena una version desactualizada.

### Cuando se consulta el corpus

Nunca en la conversacion ni en la generacion del PRD. Solo en el paso 4, al
generar o actualizar el documento tecnico. Las consultas lanzadas y los
fragmentos recuperados quedan visibles en la barra lateral, apartado **Trazas
del RAG**.

### Detalles de la indexacion y la recuperacion

- **Un documento por fichero, sin fragmentar.** Cada Markdown del corpus se
  indexa completo, sin trocear ni solapar, como exige el enunciado. Por eso no
  hay parametros de chunking: `RAG_K` son documentos enteros por consulta.
- **Carga con Unstructured.** `UnstructuredMarkdownLoader` interpreta el
  Markdown, asi que el texto indexado no conserva su sintaxis literal.
- **`task_type` en los embeddings.** Gemini proyecta el mismo texto de forma
  distinta segun su uso, asi que se indexa con `RETRIEVAL_DOCUMENT` y se consulta
  con `RETRIEVAL_QUERY` (`config.get_embeddings`). Usar el tipo equivocado
  degrada la recuperacion.
- **Indexacion por lotes.** Se indexa en lotes de `BATCH_SIZE` fragmentos (32 por
  defecto), con progreso en la barra lateral: una sola peticion con el corpus
  entero puede superar el tamano maximo o agotar el limite de ratio del tier
  gratuito.
- **La coleccion no se crea al consultar.** `get_vectorstore` lanza
  `IndiceNoDisponible` si el indice no existe, en lugar de devolver una coleccion
  vacia. Si fallan todas las consultas, el error se propaga. Un documento tecnico
  generado sin contexto por un fallo silencioso es peor que un error visible.

### Gestion de errores de validacion

`chains/_common.py` ejecuta la cadena con `with_structured_output`. Si Pydantic
rechaza la salida, reintenta hasta dos veces devolviendo al modelo el mensaje de
error exacto. Si se agotan los reintentos, la funcion devuelve el error y
`state.py` **conserva la ultima version valida**: la interfaz avisa del problema
sin perder el trabajo anterior.

---

## 2. Ejecucion en local

> **Version de Python: 3.11, 3.12 o 3.13.** `chromadb` depende de
> `onnxruntime`, que aun no publica ruedas para Python 3.14 ni 3.15: en esas
> versiones la instalacion falla con `ResolutionImpossible`. El proyecto se ha
> verificado con Python 3.12.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # y rellenar la clave del proveedor
python -m rag.ingest
streamlit run app.py
```

Si no hay un Python 3.12 instalado y se dispone de Anaconda:

```powershell
conda create -y -p .\.venv312 python=3.12 pip
.\.venv312\python.exe -m pip install -r requirements.txt
.\.venv312\python.exe -m streamlit run app.py
```

### Prueba de humo sin consumir API

```powershell
python -m tests.smoke_test
```

Comprueba los esquemas Pydantic y su validacion, la serializacion a Markdown, la
exportacion a CSV, y la indexacion y recuperacion del corpus con embeddings
deterministas falsos. No necesita credenciales.

### Credencial: Google Gemini (gratuita)

El proyecto usa por defecto **Gemini via Google AI Studio**: la clave es gratuita,
no pide tarjeta y el mismo proveedor cubre chat y embeddings, que es lo que
necesita el RAG.

1. Obtener la clave en <https://aistudio.google.com/apikey>.
2. Introducirla de una de estas dos formas:
   - **En la barra lateral de la aplicacion**, campo *Clave de API*. Solo vive
     durante esa sesion del navegador: no se guarda en disco ni se escribe en
     las variables de entorno del proceso, de modo que en un despliegue
     compartido no se filtra a otras sesiones. Es la via recomendada para que
     quien evalue la aplicacion use su propia clave.
   - **En el entorno**, copiando `.env.example` a `.env` y rellenando
     `GOOGLE_API_KEY`. Se usa cuando el campo de la barra lateral esta vacio.

La barra lateral permite ademas elegir el **modelo de chat** entre los de
`config.MODELOS` y ajustar la **temperatura** sin tocar el codigo.

El tier gratuito tiene limites de peticiones por minuto y por dia, consultables
en el propio AI Studio. Al generar documentos seguidos puede aparecer un error
429: la aplicacion lo muestra sin perder el estado, basta con reintentar.

> **Los ids de modelo de Gemini cambian a menudo** y los antiguos se retiran. Si
> una llamada falla con 404 o "model not found":
>
> ```powershell
> python -m tools.list_models
> ```
>
> y copiar un id de la lista a `LLM_MODEL` o `EMBEDDINGS_MODEL` en `.env`.

### Variables de entorno

Ver `.env.example`. Las esenciales:

| Variable | Valores | Por defecto |
| --- | --- | --- |
| `LLM_PROVIDER` | `google`, `openai` | `google` |
| `LLM_MODEL` | id del modelo de chat | `gemini-3.8-flash` |
| `EMBEDDINGS_PROVIDER` | `google`, `openai`, `huggingface` | `google` |
| `EMBEDDINGS_MODEL` | id del modelo de embeddings | `gemini-embedding-2` |
| `GOOGLE_API_KEY` / `OPENAI_API_KEY` | credencial | - (nunca en el repositorio) |
| `RAG_K` | fragmentos recuperados por consulta | `4` |

Para usar OpenAI en lugar de Gemini: descomentar `langchain-openai` en
`requirements.txt` y poner `LLM_PROVIDER=openai`, `EMBEDDINGS_PROVIDER=openai`
y `OPENAI_API_KEY` en `.env`. No hay que tocar codigo.

### Indexacion del corpus

```powershell
python -m rag.ingest
```

```powershell
python -m rag.ingest --reset
```

Si no hay clave en el entorno, el indexador la pide por consola con entrada
oculta.

Tambien puede hacerse desde la barra lateral de la aplicacion (**Indexar** /
**Reindexar**). Cada documento conserva en sus metadatos `source`, `ruta`,
`categoria` y `doc_id`, lo que permite identificar la procedencia exacta.

El corpus son los **46 documentos Markdown proporcionados por el profesorado**,
organizados en diez areas (lenguajes, backend, frontend, persistencia, busqueda,
APIs, arquitectura, seguridad, calidad y seleccion e integracion). Si cambia el
corpus, hay que reindexar.

---

## 3. Despliegue en Streamlit Community Cloud

1. Subir el repositorio a GitHub (sin `.env`).
2. En Streamlit Cloud, crear la app apuntando a `app.py` y seleccionar
   **Python 3.12** en las opciones avanzadas.
3. En **Settings > Secrets**, anadir:

   ```toml
   GOOGLE_API_KEY = "..."
   LLM_PROVIDER = "google"
   LLM_MODEL = "gemini-3.8-flash"
   EMBEDDINGS_PROVIDER = "google"
   EMBEDDINGS_MODEL = "gemini-embedding-2"
   ```

4. **El indice vectorial viaja en el repositorio.** El almacenamiento del
   contenedor es efimero y la aplicacion se duerme a las 12 horas de
   inactividad, asi que si el indice se construyera alli habria que rehacerlo
   en cada despertar. Versionado, la aplicacion desplegada nace funcionando.
   Queda atado al modelo de embeddings con el que se construyo
   (`gemini-embedding-2`): si se cambia `EMBEDDINGS_MODEL`, hay que rehacerlo
   con `python -m rag.ingest --reset` y volver a commitearlo.

### Por que `pysqlite3-binary`

La imagen de Community Cloud trae un `sqlite3` anterior al 3.35 que exige Chroma,
asi que el arranque falla con *"Your system has an unsupported version of
sqlite3"*. `requirements.txt` instala `pysqlite3-binary` solo en Linux y
`app.py` sustituye el modulo en sus primeras lineas, antes de importar nada que
arrastre `chromadb`. En local no interviene: no hay ruedas para Windows ni macOS
y el `sqlite3` del sistema ya cumple.

La version de Python hay que fijarla en el desplegable de **Advanced settings**
(`runtime.txt` no se respeta en Community Cloud). Debe estar entre 3.12 y 3.13:
`onnxruntime`, del que depende `chromadb`, no publica ruedas para 3.14 ni 3.15.

---

## 4. Ampliacion opcional: CSV para Jira

El boton **Descargar historias (CSV para Jira)** genera un CSV con una epica por
caso de uso y una historia por historia de usuario, enlazadas por `Parent Id`,
conservando ids, enunciados y criterios de aceptacion. El mapeo de campos y los
pasos de importacion estan en [`docs/mapeo_jira.md`](docs/mapeo_jira.md), que es
tambien lo que muestra el desplegable **Mapeo de campos para Jira** de la propia
aplicacion: `mapeo_jira()` lee ese fichero, asi que documentacion e interfaz no
pueden desincronizarse.

---

## 5. Guion de prueba antes de entregar

1. Idea vaga: "quiero una aplicacion de compraventa de pisos".
2. Responder a dos o tres rondas de preguntas en la fase de producto.
3. Generar el PRD. La conversacion pasa sola a la fase tecnica.
4. Pedir una correccion ("los agentes inmobiliarios tambien deben poder
   responder a las ofertas"): el PRD queda marcado como pendiente. Regenerarlo y
   comprobar que conserva los ids y el resto del contenido.
5. Responder a las preguntas tecnicas ("Python con FastAPI y PostgreSQL,
   frontend en React, despliegue en contenedores").
6. Generar el documento tecnico y comprobar en **Trazas del RAG** que las
   consultas y los documentos recuperados corresponden a esas tecnologias.
7. Volver a corregir el PRD y comprobar que el documento tecnico aparece como
   pendiente de actualizar.
8. Descargar los dos Markdown y, si procede, el CSV.

Comprobar tambien los tres errores relevantes: **sin base documental** (borrar
`chroma_db/` y generar el documento tecnico), **sin clave** (vaciar
`GOOGLE_API_KEY`) y **salida estructurada invalida** (se gestiona con reintentos
y conserva la ultima version valida).

## 6. Correspondencia con la rubrica

| Nº | Criterio | Donde se implementa |
| --- | --- | --- |
| 1 | Conversacion | `chains/clarify.py` (dos fases), `state.knowledge_summary` |
| 2 | Contexto y revisiones | `state.py` (pendientes), `chains/prd.py` (parametro `prd_actual`) |
| 3 | Generacion estructurada | `models/schemas.py` + `with_structured_output` |
| 4 | Validacion | `chains/_common.py`, `state.guardar_documento` |
| 5 | Preparacion del RAG | `rag/ingest.py` (sin fragmentar, con procedencia) |
| 6 | Uso selectivo del RAG | `chains/tech_extract.py` + `rag/retrieve.py` |
| 7 | Interfaz y descargas | `app.py`, `exporters/markdown.py` |
| 8 | Reproducibilidad | este README y `requirements.txt` |
| 9-10 | CSV opcional | `exporters/jira_csv.py`, `docs/mapeo_jira.md` |

---

Autor: Alvaro Toledano. Master en Inteligencia Artificial, PLNA - Unidad 6.
