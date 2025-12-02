import gradio as gr
from .rag import RAGAgent

# Initialize the Agent
agent = RAGAgent()

def run_ingest(topic, start_date):
    """Wrapper for the ingestion button"""
    if not topic:
        return "Please enter a topic."
    return agent.ingest_new_data(topic, start_date)

# --- Define the UI Layout ---
# FIX: Removed 'theme' argument to fix the TypeError
with gr.Blocks() as demo:
    
    gr.Markdown("# 🏥 AI Medical Research Assistant")
    gr.Markdown("Search PubMed, Index Literature, and Chat with Evidence.")
    
    with gr.Tabs():
        # TAB 1: Chat Interface
        with gr.TabItem("💬 Research Chat"):
            chatbot = gr.ChatInterface(
                fn=agent.answer_question,
                examples=[
                    "What are the treatments for endometriosis?",
                    "Efficacy of hormonal therapy in PCOS",
                    "Side effects of ibuprofen"
                ],
                title="Ask the Assistant",
                description="Ask a question to search through the indexed medical literature."
            )
            
        # TAB 2: Data Management
        with gr.TabItem("⚙️ Knowledge Base"):
            gr.Markdown("### Update the Knowledge Base")
            gr.Markdown("Fetch fresh data from PubMed to update the AI's memory.")
            
            with gr.Row():
                topic_input = gr.Textbox(label="Research Topic", value="menstruation", placeholder="e.g. covid-19, diabetes")
                date_input = gr.Textbox(label="Start Date (YYYY/MM/DD)", value="2023/01/01")
            
            ingest_btn = gr.Button("Fetch & Index New Data", variant="primary")
            status_output = gr.Textbox(label="System Status", interactive=False)
            
            # Button Click Event
            ingest_btn.click(
                fn=run_ingest,
                inputs=[topic_input, date_input],
                outputs=[status_output]
            )

if __name__ == "__main__":
    demo.launch()