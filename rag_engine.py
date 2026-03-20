import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# 1. LLAVES
# ==========================================
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    print("Error: No se encontró la API Key en el archivo .env")


# ==========================================
# 2. CARGA EL DOCUMENTO
# ==========================================
print("--- Cargando PDF... ---")
loader = PyPDFLoader("practicas-gob-antioquia.pdf")
paginas = loader.load()


# ==========================================
# 3. PICAR EL DOCUMENTO EN TROZOS (CHUNKS)
# ==========================================
print("--- Picando el documento en trozos... ---")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)
chunks = text_splitter.split_documents(paginas)



# ==========================================
# 4. CONVERTIR A NÚMEROS (EMBEDDINGS)
# ==========================================
# Explicación: El "Traductor" que vuelve el texto en coordenadas (vectores).
# Modelo: "intfloat/multilingual-e5-large" es un modelo de embeddings multilingüe y sirve para español.
embeddings_model = HuggingFaceEmbeddings(
    model_name="intfloat/multilingual-e5-large"
)


# ==========================================
# 5. CREAR O CARGAR LA BASE DE DATOS DE VECTORES (VECTORSTORE)
# ==========================================
# Explicación: Aquí guardamos los trozos en una base de datos local.
if os.path.exists("./base_de_datos"):
    print("--- Cargando base de datos existente... ---")
    vectorstore = Chroma(
        persist_directory="./base_de_datos",
        embedding_function=embeddings_model
    )
else:
    print("--- Creando base de datos nueva... ---")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings_model,
        persist_directory="./base_de_datos"
    )
    


# ==========================================
# 6. CONFIGURAR EL BUSCADOR (RETRIEVER)
# ==========================================
retriever = vectorstore.as_retriever(search_kwargs={"k": 10})  # k es el número de trozos que queremos recuperar



# ==========================================
# 7. CONFIGURAR EL CEREBRO (LLM) Y EL PROMPT
# ==========================================
llm = ChatGoogleGenerativeAI(
    model="gemini-flash-latest",
    google_api_key=api_key,
    temperature=0
)
    
# A. Abrimos y leemos el contenido del archivo de texto
with open("prompt_system.txt", "r", encoding="utf-8") as f:
    template_texto = f.read()

# B. Creamos el template usando el texto que acabamos de leer
prompt = ChatPromptTemplate.from_template(template_texto)


# ==========================================
# 8. FUNCION PARA LIMPIAR EL TEXTO DE LOS DOCUMENTOS
# ==========================================
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# ==========================================
# 9. ARMAR LA TUBERÍA DE DATOS (CHAIN) - RAG
# ==========================================
print("--- Armando la tubería de datos... ---")
rag_chain = (
    {
        "context": retriever | format_docs, # Busca info y la limpia
        "input": RunnablePassthrough()      # Deja pasar la pregunta tal cual
    }

    | prompt   # Junta todo en el mensaje
    | llm      # Se lo manda a la IA
    | StrOutputParser() # Nos entrega solo el texto limpio
)


# ==========================================
# 10. HACER UNA PREGUNTA Y OBTENER LA RESPUESTA
# ==========================================
pregunta = "¿Qué vacantes hay para Ingeniería Civil?"
respuesta = rag_chain.invoke(pregunta)

print("\n--- RESPUESTA FINAL ---")
print(respuesta)
