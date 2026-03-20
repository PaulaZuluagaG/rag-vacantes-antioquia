# RAG con LangChain y Gemini

Proyecto de taller que implementa un flujo **RAG** (retrieval-augmented generation) sobre un PDF: divide el documento en fragmentos, genera embeddings multilingües con Hugging Face, los guarda en **Chroma** y responde preguntas con **Google Gemini**.

## Requisitos

- Python **3.12**
- [Pipenv](https://pipenv.pypa.io/)
- Cuenta en [Google AI Studio](https://aistudio.google.com/) (API key para Gemini)

## Instalación

```bash
cd test_taller
pipenv install
```

La primera ejecución puede descargar el modelo de embeddings `intfloat/multilingual-e5-large` (varios GB).

## Configuración

1. Copia el ejemplo de variables de entorno:

   ```bash
   cp .env.example .env
   ```

2. Edita `.env` y define tu clave:

   ```env
   GOOGLE_API_KEY=tu_clave_aqui
   ```

3. Coloca el PDF en la raíz del proyecto con el nombre que usa el script (`practicas-gob-antioquia.pdf`) o ajusta la ruta en `rag_engine.py`.

> **No subas** `.env` ni claves al repositorio. Están ignorados en `.gitignore`.

## Uso

```bash
pipenv run python rag_engine.py
```

La primera vez se crea la carpeta `base_de_datos/` con el índice vectorial; en ejecuciones posteriores se reutiliza.

## Estructura

| Archivo / carpeta   | Descripción                                      |
|---------------------|--------------------------------------------------|
| `rag_engine.py`     | Carga PDF, Chroma, cadena RAG y pregunta de ejemplo |
| `prompt_system.txt` | Plantilla del prompt del sistema                 |
| `base_de_datos/`    | Persistencia de Chroma (ignorada en git)         |
| `Pipfile` / lock    | Dependencias versionadas                         |

## Dependencias principales

- `langchain-community`, `langchain-google-genai`, `langchain-huggingface`, `langchain-core`, `langchain-text-splitters`
- `chromadb`, `sentence-transformers`, `pypdf`, `python-dotenv`

Versiones concretas: ver `Pipfile`.

## Aviso

Las respuestas del modelo son **orientativas**. Para decisiones oficiales, consulta siempre la fuente primaria del documento y los canales del organismo correspondiente.

## Licencia

Especifica aquí la licencia del repositorio si la publicas (por ejemplo MIT o Apache-2.0).
