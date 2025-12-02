from .retrieval import HybridRetriever
import logging
from .config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGAgent:
    def __init__(self):
        self.retriever = HybridRetriever()
        try:
            self.retriever.load_index()
        except Exception as e:
            logger.warning(f"Index not found: {e}. User needs to ingest data first.")

    def ingest_new_data(self, topic, date_from):
        try:
            from .ingestion import PubMedPipeline
            
            pipeline = PubMedPipeline()
            logger.info(f"UI Fetching: {topic}, {date_from}")
            raw_df = pipeline.fetch_data(topic, date_from, max_results=200)
            
            if raw_df.empty:
                return "No articles found. Try a different topic or date."
            
            clean_df = pipeline.clean_data(raw_df)
            csv_path = f"{Config.DATA_DIR}/processed_pubmed.csv"
            
            try:
                clean_df.to_csv(csv_path, index=False)
            except PermissionError:
                return "ERROR: Close the Excel file! Python cannot write to 'processed_pubmed.csv' while it is open."
            
            self.retriever.create_index()
            self.retriever.index_data(csv_path)
            
            return f"Success! Fetched and indexed {len(clean_df)} articles on '{topic}'."
            
        except Exception as e:
            logger.exception("Ingestion crashed")
            return f"System Error: {str(e)}"

    def answer_question(self, query, history=[]):
        if not query.strip():
            return "Please type a question."

        try:
            results = self.retriever.search(query, top_k=5)
        except Exception:
            self.retriever.load_index()
            results = self.retriever.search(query, top_k=5)
        
        if not results:
            return "I couldn't find any relevant medical literature in the current index. Try fetching new data."

        response = f"**Found {len(results)} relevant papers:**\n\n"
        
        for i, res in enumerate(results):
            score = res.get('score', 0)
            title = res.get('title', 'No Title')
            journal = res.get('journal', 'Unknown Journal')
            abstract = res.get('abstract', 'No abstract available')
            url = res.get('url', '#')
            
            # New Fields
            pmid = res.get('pmid', 'N/A')
            authors = res.get('authors', 'Unknown')
            affiliations = res.get('affiliations', 'N/A')

            response += f"### {i+1}. {title}\n"
            response += f"**PMID:** {pmid} | **Score:** {score:.2f}\n"
            response += f"**Authors:** {authors}\n"
            if affiliations and affiliations != 'N/A':
                response += f"**Affiliation:** *{affiliations[:100]}...*\n"
            response += f"**Journal:** {journal}\n\n"
            
            response += f"> {abstract[:300]}...\n\n"
            
            if url and url != '#':
                response += f"🔗 [Read on PubMed]({url})\n\n"
            response += "---\n"
            
        return response