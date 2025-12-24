from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import OllamaLLM

# ===============================
# 1. Load PDF
# ===============================
loader = PyPDFLoader("Ekta_Integration_manager_Resume.pdf")  # update path
documents = loader.load()

# ===============================
# 2. Split text
# ===============================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = splitter.split_documents(documents)

# ===============================
# 3. Embeddings + FAISS
# ===============================
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ===============================
# 4. Ollama LLM
# ===============================
llm = OllamaLLM(
    model="gemma3:4b",   # or "llama3"
    temperature=0.2
)

# ===============================
# 5. Prompt
# ===============================
prompt = PromptTemplate(
    template="""
You are a helpful assistant.
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}
""",
    input_variables=["context", "question"]
)

# ===============================
# 6. RAG Chain (Runnable API)
# ===============================
rag_chain = (
    {
        "context": retriever,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
)

# ===============================
# 7. Chat loop
# ===============================
print("RAG Chatbot (Ollama) Ready. Type 'exit' to quit.")

while True:
    query = input("You: ")
    if query.lower() in ["exit", "quit"]:
        break

    answer = rag_chain.invoke(query)
    print("Bot:", answer)