import os
from typing import List
from langchain_core.documents import Document

def format_context(documents: List[Document]) -> str:
    """
    Formates retrieved ChromaDB Document objects into a clean, readable text block.
    """
    if not documents:
        return "No business records retrieved from the database."
        
    formatted_chunks = []
    for doc in documents:
        source = doc.metadata.get("source", "Unknown file")
        # For CSVs, let's display the row number for additional grounding clarity
        row_str = f" (Row {doc.metadata['row_index']})" if "row_index" in doc.metadata else ""
        formatted_chunks.append(f"- [{source}{row_str}]: {doc.page_content}")
        
    return "\n".join(formatted_chunks)


def query_gemini(prompt: str, api_key: str) -> str:
    """
    Queries the Gemini Cloud API using the official google-generativeai SDK.
    This provides a zero-setup cloud operation using the active API key.
    """
    print("[Chatbot] Sending prompt to Gemini 2.5 Flash Cloud LLM...")
    if not api_key:
        return "Error: Gemini API Key is missing. Please ensure your GEMINI_API_KEY is configured in your .env file."
        
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        # Use gemini-2.5-flash as the fast, lightweight generally available model
        model = genai.GenerativeModel("gemini-2.5-flash")
        
        # Configure model parameters for tight factual grounding
        generation_config = genai.types.GenerationConfig(
            temperature=0.2,
        )
        
        response = model.generate_content(prompt, generation_config=generation_config)
        return response.text.strip()
    except ImportError:
        return "Error: The 'google-generativeai' package is not installed. Please check your requirements.txt setup."
    except Exception as e:
        return f"Gemini API Error: {str(e)}\n\nPlease verify that your API key is correct and active."


def generate_grounded_answer(
    query: str,
    context_docs: List[Document],
    gemini_api_key: str = None
) -> str:
    """
    Orchestrates the RAG step:
    1. Formats retrieved document context.
    2. Builds the grounding prompt.
    3. Triggers the Gemini 2.5 Flash LLM.
    """
    # Format the retrieved database rows into a clear block
    formatted_context = format_context(context_docs)
    
    # Construct the RAG prompt
    # The prompt explicitly instructs the LLM to ground its answers in the retrieved records.
    system_prompt = (
        "You are SmartBiz AI, an expert business analyst and AI assistant for small shops, boutiques, and MSMEs.\n"
        "Your task is to answer the user's business question based strictly on the retrieved records provided below.\n\n"
        "Instructions:\n"
        "- Ground your insights fully on the retrieved database records.\n"
        "- If the answer can be derived from the data (e.g. low stock, sales rankings), perform simple additions or comparisons and present them clearly in bullet points.\n"
        "- If the retrieved records do not contain the answer, politely explain that your current business data doesn't have details for this specific question, but then offer highly relevant, practical, general business advice to help the owner.\n\n"
        f"Retrieved Business Records:\n"
        "----------------------------------------\n"
        f"{formatted_context}\n"
        "----------------------------------------\n\n"
        f"User's Question: {query}\n\n"
        "SmartBiz AI Insights:"
    )
    
    # Load API key from environment if not passed explicitly
    active_key = gemini_api_key or os.getenv("GEMINI_API_KEY")
    return query_gemini(system_prompt, api_key=active_key)

