import os
from typing import List
from langchain_core.embeddings import Embeddings

try:
    from langchain_huggingface import HuggingFaceEmbeddings
    HAS_LOCAL_EMBEDDINGS = True
except Exception as e:
    print(f"[Embedder] Warning: Local HuggingFace embeddings failed to load: {e}")
    HAS_LOCAL_EMBEDDINGS = False

class GeminiEmbeddingsFallback(Embeddings):
    """
    Custom LangChain Embeddings wrapper using google-generativeai.
    This bypasses sentence-transformers, transformers, and torch dependencies entirely,
    preventing any Python 3.13 standard library pathlib conflicts on standard user terminals!
    """
    def __init__(self, model_name: str = "models/gemini-embedding-001"):
        self.model_name = model_name
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            # Try loading from dotenv configuration
            from dotenv import load_dotenv
            load_dotenv()
            if not os.getenv("GEMINI_API_KEY"):
                load_dotenv(dotenv_path=".env.template")
            self.api_key = os.getenv("GEMINI_API_KEY")
            
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        import google.generativeai as genai
        genai.configure(api_key=self.api_key)
        try:
            response = genai.embed_content(
                model=self.model_name,
                content=texts,
                task_type="retrieval_document"
            )
            return response['embedding']
        except Exception as e:
            print(f"[Gemini Embeddings] Error embedding documents: {e}")
            # Return zero vectors matching expected 3072 size to prevent breaking ChromaDB
            return [[0.0] * 3072 for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        import google.generativeai as genai
        genai.configure(api_key=self.api_key)
        try:
            response = genai.embed_content(
                model=self.model_name,
                content=text,
                task_type="retrieval_query"
            )
            return response['embedding']
        except Exception as e:
            print(f"[Gemini Embeddings] Error embedding query: {e}")
            return [0.0] * 3072

def get_embedding_model():
    """
    Tries to return local HuggingFace embeddings. If local dependencies are broken
    (e.g., Python 3.13 pathlib compatibility issues), falls back to Google's cloud-based
    gemini-embedding-001 model seamlessly.
    """
    if HAS_LOCAL_EMBEDDINGS:
        print("[Embedder] Initializing local HuggingFace sentence-transformers/all-MiniLM-L6-v2 embeddings model...")
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            print("[Embedder] Local embedding model initialized successfully.")
            return embeddings
        except Exception as e:
            print(f"[Embedder] Local HuggingFace init failed: {e}. Switching to Gemini Cloud Embeddings.")
            
    print("[Embedder] Initializing Gemini Cloud Embeddings (gemini-embedding-001)...")
    return GeminiEmbeddingsFallback()

