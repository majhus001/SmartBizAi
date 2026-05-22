import os
import pandas as pd
import gradio as gr
from dotenv import load_dotenv

# Import our helper modules
from utils.file_loader import process_uploaded_file
from utils.vector_store import LocalVectorStore
from utils.chatbot import generate_grounded_answer, format_context

# Load environment variables (e.g., GEMINI_API_KEY from .env file or fallback to .env.template)
load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    load_dotenv(dotenv_path=".env.template")

# Initialize the vector store singleton
vector_store = LocalVectorStore()

# Global state to keep track of the currently loaded filename
current_file_name = "None"
current_df = pd.DataFrame(columns=["No Data Loaded"])

# Custom premium styling using deep, harmonious dark blues, slates, and neon indigo/cyan accents
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@300;400;500;600;700;800;900&display=swap');

body {
    background-color: #f8fafc;
}
.gradio-container {
    font-family: 'Outfit', 'Inter', sans-serif !important;
    background: radial-gradient(circle at top right, rgba(99, 102, 241, 0.08), transparent 600px),
                radial-gradient(circle at bottom left, rgba(56, 189, 248, 0.06), transparent 600px),
                #f8fafc !important;
    color: #0f172a !important;
}

/* Ensure labels, headings and general texts are beautiful and highly readable */
.gradio-container label, .gradio-container p, .gradio-container h3 {
    color: #1e293b !important;
}

code {
    background: rgba(241, 245, 249, 1) !important;
    color: #4f46e5 !important;
    border: 1px solid rgba(99, 102, 241, 0.15) !important;
    border-radius: 4px !important;
    padding: 2px 6px !important;
    font-family: monospace !important;
    font-size: 0.9em !important;
}

/* Glass Panels with glowing light-indigo borders and soft slate shadows */
.glass-panel {
    background: rgba(255, 255, 255, 0.75) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(99, 102, 241, 0.16) !important;
    border-radius: 16px !important;
    padding: 22px !important;
    box-shadow: 0 10px 25px -5px rgba(148, 163, 184, 0.18), 
                0 0 15px 0 rgba(99, 102, 241, 0.02) !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    margin-bottom: 16px !important;
}
.glass-panel:hover {
    border-color: rgba(99, 102, 241, 0.35) !important;
    box-shadow: 0 15px 35px -5px rgba(148, 163, 184, 0.3), 
                0 0 25px 0 rgba(99, 102, 241, 0.07) !important;
}

/* Header Area with light border gradients and subtle glow */
.app-header {
    text-align: center;
    margin-bottom: 25px;
    padding: 24px;
    background: linear-gradient(135deg, rgba(224, 231, 255, 0.45) 0%, rgba(241, 245, 249, 0.5) 100%);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(99, 102, 241, 0.18);
    border-radius: 16px;
    box-shadow: 0 8px 24px 0 rgba(148, 163, 184, 0.12);
}
.app-title {
    font-size: 3rem;
    font-weight: 900;
    letter-spacing: -0.04em;
    background: linear-gradient(to right, #4f46e5, #6366f1, #0ea5e9);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
.app-subtitle {
    font-size: 1.15rem;
    font-weight: 500;
    color: #475569;
    letter-spacing: 0.01em;
}

/* Primary buttons styling with nice scale translations on hover */
.primary-btn {
    background: linear-gradient(135deg, #4f46e5 0%, #3b82f6 100%) !important;
    color: #ffffff !important;
    border: none !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 14px 0 rgba(79, 70, 229, 0.22) !important;
    transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
    cursor: pointer !important;
}
.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px 0 rgba(79, 70, 229, 0.35) !important;
    filter: brightness(1.06) !important;
}
.primary-btn:active {
    transform: translateY(0) !important;
}

/* Secondary buttons (e.g. quick prompt chips or load demo data) */
.secondary-btn {
    background: rgba(241, 245, 249, 0.85) !important;
    color: #334155 !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    font-weight: 500 !important;
    border-radius: 10px !important;
    transition: all 0.2s ease !important;
}
.secondary-btn:hover {
    background: rgba(226, 232, 240, 0.95) !important;
    border-color: rgba(99, 102, 241, 0.25) !important;
    color: #0f172a !important;
    transform: translateY(-1px) !important;
}

/* Customizing the Active Dataset Table and Dataframe */
.gr-dataframe {
    border-radius: 12px !important;
    border: 1px solid rgba(99, 102, 241, 0.15) !important;
    background: rgba(255, 255, 255, 0.7) !important;
}

/* Custom Accordion and RAG Source Inspector matching rows styling */
.gr-accordion {
    border: 1px solid rgba(99, 102, 241, 0.16) !important;
    border-radius: 12px !important;
    background: rgba(255, 255, 255, 0.65) !important;
    margin-top: 15px !important;
    overflow: hidden;
}
.gr-accordion ul {
    list-style-type: none !important;
    padding-left: 0 !important;
    margin: 0 !important;
}
.gr-accordion li {
    background: rgba(248, 250, 252, 0.85) !important;
    border: 1px solid rgba(99, 102, 241, 0.12) !important;
    border-radius: 8px !important;
    padding: 12px 16px !important;
    margin-bottom: 8px !important;
    font-size: 0.92rem !important;
    line-height: 1.45 !important;
    color: #334155 !important;
    transition: all 0.2s ease !important;
}
.gr-accordion li:hover {
    border-color: rgba(99, 102, 241, 0.26) !important;
    background: rgba(241, 245, 249, 0.95) !important;
}
"""

def handle_file_upload(file):
    """
    Called when a user uploads a new business file (CSV or TXT).
    Processes it, clears the vector db, and indexes the new contents.
    """
    global current_file_name, current_df
    
    if file is None:
        return "⚠️ No file uploaded.", pd.DataFrame(columns=["No Data Loaded"])
        
    file_path = file.name
    base_name = os.path.basename(file_path)
    
    try:
        # Load and chunk the uploaded file
        chunks = process_uploaded_file(file_path)
        if not chunks:
            return f"❌ Failed to parse any text or rows from {base_name}.", pd.DataFrame(columns=["Parsing Failed"])
        
        # Clear local ChromaDB database to store the new business record
        vector_store.clear_database()
        
        # Add new text chunks to ChromaDB
        indexed_count = vector_store.add_documents(chunks)
        
        # Record file metadata globally
        current_file_name = base_name
        
        # Generate df preview for Data Viewer tab
        _, ext = os.path.splitext(base_name.lower())
        if ext == ".csv":
            current_df = pd.read_csv(file_path)
        else:
            # For txt files, read a snippet to show in table
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                snippet = f.read(5000) # first 5000 chars
            current_df = pd.DataFrame({"Text Content Snippet": [snippet]})
            
        success_msg = (
            f"✅ **File Loaded Successfully!**\n"
            f"- **Filename**: `{current_file_name}`\n"
            f"- **Semantic Chunks Indexed**: `{indexed_count}`\n"
            f"- **Vector Store**: Saved in `chroma_db/` folder.\n\n"
            f"You can now ask questions about this data in the Chatbot!"
        )
        return success_msg, current_df
        
    except Exception as e:
        return f"❌ Error processing file: {str(e)}", pd.DataFrame(columns=["Error Loading"])


def handle_load_demo(data_type):
    """
    Simulates uploading a file by copying the sample sales or inventory dataset paths.
    Allows students to start testing immediately with a single click.
    """
    if data_type == "sales":
        demo_path = os.path.abspath("business_files/sample_sales.csv")
    else:
        demo_path = os.path.abspath("business_files/sample_inventory.csv")
        
    class MockFile:
        def __init__(self, name):
            self.name = name
            
    mock_file = MockFile(demo_path)
    return handle_file_upload(mock_file)


def handle_chat(message, history):
    """
    Core RAG chatbot interaction:
    1. Retrieval: Query ChromaDB for top 4 semantically matching chunks.
    2. Generation: Ask Gemini to answer based strictly on this context.
    """
    if not message.strip():
        return "", history, "Prompt cannot be empty."
        
    # Check if a database is actually loaded
    if vector_store.vector_store is None:
        error_resp = (
            "⚠️ **No business records are loaded yet.**\n\n"
            "Please upload a CSV/TXT file or click one of the 'Load Demo Data' buttons "
            "in the left sidebar before asking questions."
        )
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": error_resp})
        return "", history, "No database loaded."
        
    # Step 1: Query ChromaDB for semantically similar chunks (Top K = 4)
    retrieved_docs = vector_store.retrieve_context(message, k=4)
    
    # Format a preview of the retrieved documents for our "RAG Source Inspector" UI
    inspector_text = format_context(retrieved_docs)
    
    # Step 2: Query the LLM with the context stuffed into the prompt
    # Load Gemini API Key directly from environment variable
    import os
    gemini_key = os.getenv("GEMINI_API_KEY")
    if not gemini_key:
        answer = (
            "❌ **Error**: `GEMINI_API_KEY` is not set in your `.env` file.\n\n"
            "Please ensure you have created a `.env` file in the `SmartBizAI` directory "
            "containing your key, for example:\n"
            "`GEMINI_API_KEY=AIzaSyYourKeyHere`\n"
            "Then, restart the application to load the key!"
        )
    else:
        answer = generate_grounded_answer(
            query=message,
            context_docs=retrieved_docs,
            provider="Gemini (Cloud)",
            gemini_api_key=gemini_key
        )
    
    # Add conversation pair to Gradio Chatbot history
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": answer})
    
    # Return: (Clear input textbox, Updated history, Raw source inspector text)
    return "", history, inspector_text


# Build the Gradio Blocks interface
with gr.Blocks(title="SmartBiz AI - RAG Insights Assistant") as demo:
    
    # 1. Header Area
    with gr.Row(elem_classes=["app-header"]):
        with gr.Column():
            gr.Markdown(
                "<div class='app-title'>📈 SmartBiz AI</div>"
                "<div class='app-subtitle'>AI-Powered Business Insights Assistant for MSMEs & Shops</div>",
                elem_id="header-text"
            )
            
    # 2. Main Body Layout (Left Controls Sidebar / Right Main Panels)
    with gr.Row():
        
        # LEFT COLUMN: Control Panel (Files & LLM Settings)
        with gr.Column(scale=1, min_width=320):
            
            # Sub-card: Data Source File Uploader
            with gr.Group(elem_classes=["glass-panel"]):
                gr.Markdown("### 📂 1. Upload Business Records")
                file_input = gr.File(
                    label="Upload CSV or TXT Business File",
                    file_types=[".csv", ".txt"],
                    interactive=True
                )
                
                upload_btn = gr.Button("⚙️ Process & Index File", elem_classes=["primary-btn"])
                
                gr.Markdown("<p style='text-align: center; margin: 10px 0; color: #64748b;'>-- OR --</p>")
                
                with gr.Row():
                    demo_sales_btn = gr.Button("🛒 Load Sample Sales", elem_classes=["secondary-btn"], size="sm")
                    demo_inv_btn = gr.Button("📦 Load Sample Inventory", elem_classes=["secondary-btn"], size="sm")
            
            # Sub-card: Unified System Status Dashboard
            with gr.Group(elem_classes=["glass-panel"]):
                gr.Markdown("### ⚡ System Status Dashboard")
                gr.Markdown(
                    "🤖 **Active AI Engine**: `Gemini 2.5 Flash` <span style='display: inline-block; width: 8px; height: 8px; background-color: #10b981; border-radius: 50%; margin-left: 5px; box-shadow: 0 0 8px #10b981;'></span> (Cloud Active)\n\n"
                    "🔑 **Credentials**: Loaded from `.env` file\n\n"
                    "📂 **Vector Store State**:"
                )
                status_box = gr.Markdown(
                    "⚠️ *No database loaded yet.*\n\n"
                    "Upload a CSV/TXT business record or load a sample dataset to initialize the vector database."
                )
                
        # RIGHT COLUMN: Interactive Workspaces
        with gr.Column(scale=2):
            
            # Create interactive tabs
            with gr.Tabs():
                
                # TAB 1: Chatbot Workspace
                with gr.Tab("💬 Business Chatbot"):
                    with gr.Column():
                        # Main chatbot log
                        chatbot = gr.Chatbot(
                            label="SmartBiz Assistant Conversational Logs",
                            height=420
                        )
                        
                        # Input prompt text area
                        with gr.Row():
                            msg_input = gr.Textbox(
                                label="Ask a business question about your records",
                                placeholder="E.g., 'What products are low in stock?' or 'Which product generates the most revenue?'",
                                scale=8
                            )
                            send_btn = gr.Button("Submit", elem_classes=["primary-btn"], scale=1)
                        
                        # Quick chips for common questions
                        gr.Markdown("⚡ **Quick Workshop Prompts (Click to ask instantly):**")
                        with gr.Row():
                            chip1 = gr.Button("What should I restock? (Inventory)", size="sm", elem_classes=["secondary-btn"])
                            chip2 = gr.Button("Which products sell the most? (Sales)", size="sm", elem_classes=["secondary-btn"])
                            chip3 = gr.Button("Summarize current low stock items", size="sm", elem_classes=["secondary-btn"])
                            
                        # RAG Context inspector accordion
                        with gr.Accordion("🔍 RAG Source Inspector (See matching database lines sent to LLM)", open=False):
                            inspector_view = gr.Markdown(
                                "*No question asked yet. Match information will populate here as you query SmartBiz AI.*",
                                line_breaks=True
                            )
                            
                # TAB 2: Table Data Viewer
                with gr.Tab("📋 Active Dataset Viewer"):
                    gr.Markdown("### 🔍 Live Active Dataset Records")
                    gr.Markdown("Below is a table preview of the business CSV/TXT records currently parsed and vectorized in ChromaDB.")
                    data_viewer = gr.DataFrame(
                        value=current_df,
                        interactive=False,
                        wrap=True
                    )
                    

                            
    # --- Wire Event Triggers ---
    
    # Connect indexing logic for uploading new files
    upload_btn.click(
        fn=handle_file_upload,
        inputs=[file_input],
        outputs=[status_box, data_viewer]
    )
    
    # Load and process sample CSV files automatically
    demo_sales_btn.click(
        fn=lambda: handle_load_demo("sales"),
        inputs=[],
        outputs=[status_box, data_viewer]
    )
    demo_inv_btn.click(
        fn=lambda: handle_load_demo("inventory"),
        inputs=[],
        outputs=[status_box, data_viewer]
    )
    
    # Submit query via send button or Enter key press
    submit_event_inputs = [msg_input, chatbot]
    submit_event_outputs = [msg_input, chatbot, inspector_view]
    
    send_btn.click(
        fn=handle_chat,
        inputs=submit_event_inputs,
        outputs=submit_event_outputs
    )
    msg_input.submit(
        fn=handle_chat,
        inputs=submit_event_inputs,
        outputs=submit_event_outputs
    )
    
    # Wire quick-select prompt chips
    def load_chip_prompt(prompt_text):
        # Simply returns the text to fill the message input box
        return prompt_text
        
    chip1.click(fn=lambda: load_chip_prompt("What should I restock?"), inputs=[], outputs=[msg_input])
    chip2.click(fn=lambda: load_chip_prompt("Which products sell the most?"), inputs=[], outputs=[msg_input])
    chip3.click(fn=lambda: load_chip_prompt("Summarize current low stock items and list their suppliers"), inputs=[], outputs=[msg_input])

# Start the application
if __name__ == "__main__":
    # Launch Gradio interface. setting share=False makes it standard local. 
    # Students can set share=True to generate a public link to share with their friends!
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        css=custom_css
    )
