import os
from typing import List
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from core.config import settings

def load_document(file_path: str) -> List[Document]:
    """Loads a PDF document and returns a list of pages."""
    print(f"Loading document from {file_path}...")
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    print(f"Loaded {len(docs)} pages.")
    return docs

def split_documents(docs: List[Document], chunk_size: int = 500, chunk_overlap: int = 50) -> List[Document]:
    """Splits documents into smaller chunks for vectorization."""
    print("Splitting document into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")
    return chunks

def get_embeddings():
    """Initializes and returns the appropriate embeddings model."""
    if os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"):
        print("Initializing Google Generative AI Embeddings...")
        return GoogleGenerativeAIEmbeddings(model=settings.EMBEDDING_MODEL)
    else:
        print("Initializing HuggingFace Embeddings (Local)...")
        return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def setup_vector_store(chunks: List[Document]) -> QdrantVectorStore:
    """Stores chunks in the Qdrant server and returns the vector store instance."""
    print(f"Storing chunks in Qdrant Server at {settings.QDRANT_URL}...")
    embeddings = get_embeddings()
    
    # Connect to the running Qdrant server
    qdrant = QdrantVectorStore.from_documents(
        chunks,
        embeddings,
        url=settings.QDRANT_URL,
        collection_name=settings.COLLECTION_NAME,
        force_recreate=True # Overwrites collection if it already exists for clean testing
    )
    print("Successfully created and populated vector store in Qdrant server.")
    return qdrant

def retrieve_and_print(vector_store: QdrantVectorStore, query: str, top_k: int = 2):
    """Retrieves top matches for a query from the vector store and prints them."""
    print(f"\nPerforming test retrieval for query: '{query}'")
    
    # Turn Qdrant vector store into a retriever
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    
    # Retrieve top matches
    results = retriever.invoke(query)
    
    print("\n" + "="*40)
    print("RETRIEVAL OVERVIEW")
    print("="*40)
    
    # Loop through results and print page_content
    for i, result in enumerate(results, 1):
        print(f"\n--- Result {i} ---")
        print(result.page_content)
        
    print("\n" + "="*40)

def main():
    pdf_path = "./data/sample.pdf"
    
    # 1. Prepare Data
    if not os.path.exists(pdf_path):
        print(f"Error: Could not find '{pdf_path}'.")
        print("Please place a text-searchable PDF named 'sample.pdf' in the 'data' folder and run this script again.")
        return

    # 2. Build Pipeline
    docs = load_document(pdf_path)
    chunks = split_documents(docs)
    
    # 3. Store in Qdrant Server
    vector_store = setup_vector_store(chunks)

    # 4. Test Retrieval
    query = "Who is the Chief Engineer of Project Nexus, and what is the emergency override code?"
    retrieve_and_print(vector_store, query)

if __name__ == "__main__":
    main()
