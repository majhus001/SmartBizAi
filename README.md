# SmartBiz AI 📈

SmartBiz AI is a beginner-friendly, local Retrieval-Augmented Generation (RAG) assistant designed for small shops and MSMEs (Micro, Small, and Medium Enterprises). 

This application allows shop owners and students to upload standard CSV or TXT business records (such as sales transactions, stock inventory logs, or purchase sheets) and ask natural language business questions. SmartBiz AI processes the text, stores it inside a local vector database, performs semantic search to retrieve relevant matching lines, and generates context-grounded insights.

---

## 🎓 Core AI Concepts Explained

This project is built to demonstrate the foundational concepts of modern AI. Below are short, easy-to-understand explanations of the core terms.

```
       [ User Question ]
               │
               ▼
   [ Embed user query ] ──────────► [ Semantic Search in Vector DB ]
               │                                │
               │ (Inject as Context)            │ (Retrieve Top Chunks)
               ▼                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     Augmented Prompt                            │
│ "Based strictly on the records below, answer the question..."   │
│ Context: [Matching CSV rows from ChromaDB]                      │
└─────────────────────────────────────────────────────────────────┘
               │
               ▼
        [ LLM Brain ] (Ollama or Gemini)
               │
               ▼
     [ Grounded Business Answer ]
```

### 1. What is RAG? (Retrieval-Augmented Generation)
Large Language Models (like GPT, Llama, or Gemini) are general intelligences trained on public internet data. They do *not* know your private store transactions or what inventory you have in stock.
**RAG** solves this problem without expensive retraining or fine-tuning:
- **Retrieval**: When you ask a question, the system searches your uploaded files for the most relevant lines.
- **Augmentation**: The system inserts (injects) those relevant lines directly into the prompt.
- **Generation**: The LLM reads the custom prompt and generates an answer *grounded* strictly on your private file content.

### 2. What is Semantic Search?
Traditional keyword search looks for exact character matches. If you search for "restock", it will fail if your spreadsheet only contains the words "low stock" or "replenish".
**Semantic Search** understands the *meaning* behind words. It matches "restock" with "low quantities" or "suppliers" because it looks at the concept behind your query, not just the spelling.

### 3. How Embeddings Work
An **embedding** is the mathematical secret behind semantic search. 
An AI model (in our case, `sentence-transformers/all-MiniLM-L6-v2`) reads a sentence and translates it into a long list of numbers called a **vector** (384 numbers for MiniLM). 
- Similar sentences (e.g., "The bread is out of stock" and "No bread remaining in the bakery") get mapped to vectors that are extremely close to each other in mathematical space.
- Different sentences (e.g., "Avocados are in stock" and "Dark chocolate is delicious") get mapped far apart.

### 4. Why Vector Databases are Used
Standard databases (like SQL or Excel sheets) excel at exact keyword filtering or numerical queries. However, they cannot quickly calculate "which lines of text have the most similar mathematical vectors".
**Vector Databases** (like ChromaDB) are specifically built to store embeddings and perform lightning-fast comparison calculations (like cosine similarity) to find the most semantically relevant text chunks in milliseconds.

---

## 🛠️ Tech Stack & Requirements

- **Frontend**: `Gradio` (Beautiful, premium, dark-themed responsive GUI)
- **Backend Orchestrator**: `LangChain`
- **Vector Database**: `ChromaDB` (Persistent, local-disk database)
- **Embedding Model**: `sentence-transformers` (`all-MiniLM-L6-v2` - 100% local, runs on standard CPUs)
- **Primary LLM**: `Ollama` (Local model, runs `tinyllama` or `llama3`)
- **Fallback LLM**: `Gemini API` (Cloud-based, free tier)

---

## 🚀 Setup & Installation Guide

This project runs 100% locally on standard laptops (Windows, macOS, or Linux).

### Option A: Running Locally in VS Code

#### Step 1: Clone or Open the Directory
Open your terminal and navigate to the `SmartBizAI` folder:
```bash
cd SmartBizAI
```

#### Step 2: Set Up a Virtual Environment (Recommended)
Create and activate a clean Python virtual environment to prevent package version conflicts:
- **Windows**:
  ```powershell
  python -m venv venv
  .\venv\Scripts\activate
  ```
- **macOS/Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

#### Step 3: Install Dependencies
Install all required libraries using the package manager:
```bash
pip install -r requirements.txt
```

#### Step 4: Choose Your LLM Option

##### Method 1: Using Local Ollama (Primary)
1. Download and install **Ollama** from [ollama.com](https://ollama.com).
2. Open your terminal and start Ollama, then pull the lightweight `tinyllama` model (or `llama3` if you have 8GB+ RAM):
   ```bash
   ollama pull tinyllama
   ```
3. Keep the Ollama application running in the background.

##### Method 2: Using Gemini Free API (Fallback/No Setup)
1. If your computer does not support local model execution, you can use Google's free Gemini API.
2. Visit [Google AI Studio](https://aistudio.google.com/) and create a free API Key.
3. Duplicate the `.env.template` file in this directory and rename it to `.env`:
   ```bash
   cp .env.template .env
   ```
4. Open the `.env` file and paste your key:
   ```env
   GEMINI_API_KEY=AIzaSy...
   ```
5. You can also paste the API key directly into the application UI on startup!

#### Step 5: Launch the Application
Run the main Python file:
```bash
python app.py
```
This will start a local web server. Open the link displayed in the terminal (usually `http://127.0.0.1:7860`) in your web browser.

---

### Option B: Running in Google Colab

If you want to run this in Google Colab for a workshop demonstration:
1. Open a new Google Colab notebook.
2. In the first cell, install dependencies:
   ```python
   !pip install gradio langchain langchain-community langchain-huggingface chromadb sentence-transformers pandas google-generativeai python-dotenv
   ```
3. Upload the folders `utils/` and `business_files/` into the Colab file tree (left panel).
4. Run `app.py` in Colab with `share=True` in `demo.launch()` to generate a public URL:
   ```python
   # In app.py (bottom section):
   demo.launch(share=True)
   ```

---

## 📈 Hugging Face Spaces Deployment Steps

Hugging Face Spaces is a free service that allows you to host Python/Gradio apps on the web. It takes under 5 minutes to deploy!

### Step 1: Create a Hugging Face Account
Go to [huggingface.co](https://huggingface.co/) and sign up for a free account.

### Step 2: Create a New Space
1. Click on your profile icon in the top right and select **New Space**.
2. Name your space (e.g., `smartbiz-ai`).
3. Select **Gradio** as the SDK.
4. Choose **Blank** template.
5. Set Space hardware to **CPU Basic (Free)**.
6. Set visibility to **Public** or **Private**, then click **Create Space**.

### Step 3: Upload Your Files
You can upload your files directly using Hugging Face's web interface or Git:
1. Inside your newly created space, click on the **Files** tab.
2. Click **Add File** -> **Upload files**.
3. Upload the following files and directories from your `SmartBizAI` folder:
   - `app.py`
   - `requirements.txt`
   - `business_files/` (upload the sample CSV files)
   - `utils/` (upload all utility Python files)
   - *Do not upload `chroma_db/` or `venv/`! They will be generated dynamically by the space.*

### Step 4: Add Your Gemini API Key (Secret)
If you want to make Gemini Cloud RAG available in your deployed space:
1. Inside your Space, click on the **Settings** tab.
2. Scroll down to **Variables and secrets**.
3. Click **New secret**.
4. Set Name to `GEMINI_API_KEY` and Value to your Google AI Studio API Key.
5. Click **Save**.

### Step 5: Run and Share!
Hugging Face will automatically build your Gradio app container. Once the status turns green to **Running**, anyone can visit your space URL, upload business files, and test your RAG chatbot!

---

## 📋 Example Questions to Test

Ensure you click **"Load Sample Sales"** or **"Load Sample Inventory"** in the sidebar (or upload your own file) to run these:

### With Inventory Data Loaded:
1. *"What should I restock?"*
   - *(RAG retrieves inventory levels and compares them against reorder points. It will identify Greek Yogurt and Organic Honey!)*
2. *"Which products are low in stock?"*
3. *"Who supplies Organic Honey?"*
   - *(RAG retrieves HoneyBee Farms from the Supplier column.)*

### With Sales Data Loaded:
1. *"Which products generate the most revenue?"*
   - *(RAG retrieves revenue logs and summarizes that Dark Chocolate and Paper Towels had top numbers.)*
2. *"What are my total sales for Organic Honey?"*
3. *"Show me the transactions from May 2nd, 2026."*

---

## 🧑‍💻 File Directory Explanation

- [app.py](file:///c:/Users/user/Desktop/Projects/myproject7/AI-Workshop/SmartBizAI/app.py): Renders the Gradio interface and manages user uploads, triggers, and state.
- [utils/file_loader.py](file:///c:/Users/user/Desktop/Projects/myproject7/AI-Workshop/SmartBizAI/utils/file_loader.py): Reads CSV/TXT. Houses the algorithm that converts dry CSV spreadsheet rows into readable sentences for semantic retrieval.
- [utils/embedder.py](file:///c:/Users/user/Desktop/Projects/myproject7/AI-Workshop/SmartBizAI/utils/embedder.py): Configures the HuggingFace sentence-transformers embeddings client.
- [utils/vector_store.py](file:///c:/Users/user/Desktop/Projects/myproject7/AI-Workshop/SmartBizAI/utils/vector_store.py): Manages local ChromaDB vector databases.
- [utils/chatbot.py](file:///c:/Users/user/Desktop/Projects/myproject7/AI-Workshop/SmartBizAI/utils/chatbot.py): Houses model query routes for local Ollama and the Gemini SDK fallback, packaging context into grounded prompt contexts.
