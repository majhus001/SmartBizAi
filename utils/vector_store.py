import os
import shutil
from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from utils.embedder import get_embedding_model

class LocalVectorStore:
    """
    LocalVectorStore wraps ChromaDB persistence and LangChain's vector search tools.
    It takes text documents, embeds them using sentence-transformers, and stores them 
    in a local database folder ('chroma_db/').
    """
    
    def __init__(self, db_dir: str = "chroma_db", collection_name: str = "smartbiz_collection"):
        # Resolve absolute path for database directory
        self.db_dir = os.path.abspath(db_dir)
        self.collection_name = collection_name
        self.embeddings = get_embedding_model()
        self.vector_store = None
        
        # Load the existing database on startup if it exists
        self.load_existing_db()
        
    def load_existing_db(self):
        """
        Attempts to load a previously persisted vector database from chroma_db/.
        """
        if os.path.exists(self.db_dir) and len(os.listdir(self.db_dir)) > 0:
            print(f"[Vector Store] Loading existing vector database from {self.db_dir}")
            try:
                self.vector_store = Chroma(
                    persist_directory=self.db_dir,
                    embedding_function=self.embeddings,
                    collection_name=self.collection_name
                )
                print("[Vector Store] Database loaded successfully.")
            except Exception as e:
                print(f"[Vector Store] Failed to load database: {e}")
                self.vector_store = None
        else:
            print("[Vector Store] No existing database found. Ready to create a new one.")
            self.vector_store = None

    def add_documents(self, documents: List[Document]) -> int:
        """
        Embeds a list of LangChain Document objects and inserts them into ChromaDB.
        """
        if not documents:
            print("[Vector Store] No documents provided to index.")
            return 0
            
        print(f"[Vector Store] Indexing {len(documents)} document chunks into local ChromaDB...")
        try:
            # If database doesn't exist yet, initialize it
            if self.vector_store is None:
                self.vector_store = Chroma.from_documents(
                    documents=documents,
                    embedding=self.embeddings,
                    persist_directory=self.db_dir,
                    collection_name=self.collection_name
                )
            else:
                # Add documents to the existing store
                self.vector_store.add_documents(documents)
            
            # Note: chroma automatically persists changes in modern versions (>=0.4)
            print("[Vector Store] Successfully indexed and persisted records.")
            return len(documents)
        except Exception as e:
            print(f"[Vector Store] Error indexing documents: {e}")
            raise e

    def retrieve_context(self, query: str, k: int = 4) -> List[Document]:
        """
        Queries ChromaDB for the top K semantically similar chunks.
        """
        if self.vector_store is None:
            print("[Vector Store] Cannot retrieve context: Database is empty or not loaded.")
            return []
            
        print(f"[Vector Store] Searching database for query: '{query}' (retrieving top {k} chunks)")
        try:
            # Perform similarity search
            results = self.vector_store.similarity_search(query, k=k)
            print(f"[Vector Store] Found {len(results)} matches.")
            return results
        except Exception as e:
            print(f"[Vector Store] Error during similarity search: {e}")
            return []

    def clear_database(self):
        """
        Deletes all stored documents and clears the physical chroma_db directory.
        This allows starting fresh with a new business file.
        """
        print(f"[Vector Store] Clearing all vectors and deleting: {self.db_dir}")
        self.vector_store = None
        
        # Completely remove the folder structure to prevent locked file bugs in Windows
        if os.path.exists(self.db_dir):
            try:
                shutil.rmtree(self.db_dir)
                print("[Vector Store] Chroma directory cleared successfully.")
            except Exception as e:
                print(f"[Vector Store] Warning: Failed to fully delete directory. It might be locked by another process: {e}")
                # Fallback: recreate the folder
                os.makedirs(self.db_dir, exist_ok=True)
