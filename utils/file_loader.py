import os
import json
import pandas as pd
from typing import List
from langchain_core.documents import Document
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    HAS_LANGCHAIN_SPLITTER = True
except Exception as e:
    print(f"[File Loader] Warning: Could not import langchain_text_splitters due to: {e}")
    print("[File Loader] Falling back to pure Python text splitter to bypass importlib.metadata bugs in Python 3.13.")
    HAS_LANGCHAIN_SPLITTER = False

if not HAS_LANGCHAIN_SPLITTER:
    class PurePythonRecursiveCharacterTextSplitter:
        """
        A high-fidelity pure-Python recursive character text splitter.
        Splits text progressively by paragraph, line, and word boundaries
        to preserve structural context without loading transformers/huggingface modules.
        """
        def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50, length_function = len):
            self.chunk_size = chunk_size
            self.chunk_overlap = chunk_overlap
            self.length_function = length_function

        def split_text(self, text: str) -> List[str]:
            paragraphs = text.split("\n\n")
            chunks = []
            current_chunk = ""
            
            for para in paragraphs:
                if self.length_function(para) <= self.chunk_size:
                    if current_chunk:
                        if self.length_function(current_chunk) + self.length_function(para) + 2 <= self.chunk_size:
                            current_chunk += "\n\n" + para
                        else:
                            chunks.append(current_chunk)
                            overlap_start = max(0, len(current_chunk) - self.chunk_overlap)
                            current_chunk = current_chunk[overlap_start:] + "\n\n" + para
                    else:
                        current_chunk = para
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                        current_chunk = ""
                    
                    lines = para.split("\n")
                    for line in lines:
                        if self.length_function(line) <= self.chunk_size:
                            if current_chunk:
                                if self.length_function(current_chunk) + self.length_function(line) + 1 <= self.chunk_size:
                                    current_chunk += "\n" + line
                                else:
                                    chunks.append(current_chunk)
                                    overlap_start = max(0, len(current_chunk) - self.chunk_overlap)
                                    current_chunk = current_chunk[overlap_start:] + "\n" + line
                            else:
                                current_chunk = line
                        else:
                            if current_chunk:
                                chunks.append(current_chunk)
                                current_chunk = ""
                                
                            words = line.split(" ")
                            for word in words:
                                if self.length_function(word) <= self.chunk_size:
                                    if current_chunk:
                                        if self.length_function(current_chunk) + self.length_function(word) + 1 <= self.chunk_size:
                                            current_chunk += " " + word
                                        else:
                                            chunks.append(current_chunk)
                                            overlap_start = max(0, len(current_chunk) - self.chunk_overlap)
                                            current_chunk = current_chunk[overlap_start:] + " " + word
                                    else:
                                        current_chunk = word
                                else:
                                    if current_chunk:
                                        chunks.append(current_chunk)
                                        current_chunk = ""
                                    for i in range(0, len(word), self.chunk_size - self.chunk_overlap):
                                        chunks.append(word[i:i+self.chunk_size])
            if current_chunk:
                chunks.append(current_chunk)
                
            return chunks


def load_text_file(file_path: str) -> List[Document]:
    """
    Reads a standard text (.txt) file and chunks it using LangChain's
    RecursiveCharacterTextSplitter. This splitter keeps paragraphs and
    sentences together, making sure context is preserved.
    """
    print(f"[File Loader] Reading text file: {file_path}")
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception as e:
        print(f"[File Loader] Error reading file: {e}")
        return []

    if HAS_LANGCHAIN_SPLITTER:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len
        )
    else:
        splitter = PurePythonRecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len
        )

    
    # Split the raw text into smaller string chunks
    chunks = splitter.split_text(content)
    
    # Package each chunk as a LangChain Document object
    # Adding metadata helps us track where this content came from
    documents = []
    file_name = os.path.basename(file_path)
    for i, chunk in enumerate(chunks):
        doc = Document(
            page_content=chunk,
            metadata={"source": file_name, "chunk_id": i, "type": "txt"}
        )
        documents.append(doc)
        
    print(f"[File Loader] Created {len(documents)} chunks from text file.")
    return documents


def load_csv_file(file_path: str) -> List[Document]:
    """
    Reads a CSV (.csv) file and converts each row into a descriptive sentence.
    This translation makes it much easier for a semantic search embedding model
    to compare and match natural language questions (e.g. "what is low in stock?")
    with structured rows.
    """
    print(f"[File Loader] Reading CSV file: {file_path}")
    try:
        # Load CSV using pandas
        df = pd.read_csv(file_path)
    except Exception as e:
        print(f"[File Loader] Error loading CSV with pandas: {e}")
        return []

    documents = []
    file_name = os.path.basename(file_path)
    
    # Iterate through each row of the dataset
    for idx, row in df.iterrows():
        # Compile a readable English sentence representing the spreadsheet row
        parts = []
        for col in df.columns:
            val = row[col]
            # Skip empty or null values
            if pd.notna(val):
                parts.append(f"{col}: {val}")
        
        # Combine parts into a single string
        row_text = f"Record in row {idx + 1}: " + ", ".join(parts)
        
        # Create a Document for this row.
        # Storing the original dictionary as metadata allows the chatbot to inspect
        # the raw record in the UI, proving how RAG works!
        doc = Document(
            page_content=row_text,
            metadata={
                "source": file_name,
                "row_index": idx + 1,
                "type": "csv",
                "original_data": json.dumps(row.to_dict())
            }
        )
        documents.append(doc)
        
    print(f"[File Loader] Created {len(documents)} document rows from CSV.")
    return documents


def process_uploaded_file(file_path: str) -> List[Document]:
    """
    Orchestration function that identifies the file type (CSV or TXT)
    and loads it accordingly.
    """
    if not file_path or not os.path.exists(file_path):
        print(f"[File Loader] File does not exist: {file_path}")
        return []
        
    _, ext = os.path.splitext(file_path.lower())
    
    if ext == ".csv":
        return load_csv_file(file_path)
    elif ext == ".txt":
        return load_text_file(file_path)
    else:
        print(f"[File Loader] Unsupported file format: {ext}")
        return []
