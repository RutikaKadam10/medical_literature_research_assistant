from elasticsearch import Elasticsearch, helpers
from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
import faiss
import logging
import os
import pickle
from .config import Config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HybridRetriever:
    def __init__(self):
        self.es = Elasticsearch(
            Config.ES_URL,
            basic_auth=(Config.ES_USER, Config.ES_PASS),
            verify_certs=False,
            ssl_show_warn=False
        )
        logger.info("Loading embedding model...")
        self.model = SentenceTransformer(Config.EMBEDDING_MODEL)
        self.faiss_index = None
        self.documents = [] 

    def create_index(self):
        """Creates the Elasticsearch index mapping."""
        if not self.es.indices.exists(index=Config.ES_INDEX):
            self.es.indices.create(
                index=Config.ES_INDEX,
                body={
                    "mappings": {
                        "properties": {
                            "pmid": {"type": "keyword"},
                            "title": {"type": "text"},
                            "abstract": {"type": "text"},
                            "authors": {"type": "text"},
                            "journal": {"type": "text"},
                            "affiliations": {"type": "text"},
                            "keywords": {"type": "text"},
                            "url": {"type": "keyword"},
                            "embedding": {"type": "dense_vector", "dims": Config.VECTOR_DIM}
                        }
                    }
                }
            )
            logger.info(f"Created ES index: {Config.ES_INDEX}")
        else:
            logger.info(f"ES index '{Config.ES_INDEX}' already exists.")

    def index_data(self, csv_path: str):
        if not os.path.exists(csv_path):
            logger.error(f"File not found: {csv_path}")
            return

        # 1. Load CSV robustly
        try:
            df = pd.read_csv(csv_path, encoding='utf-8-sig')
        except UnicodeDecodeError:
            df = pd.read_csv(csv_path, encoding='latin1')
            
        # 2. Clean columns
        df.columns = df.columns.str.lower().str.strip()
        
        # 3. Ensure PMID exists
        if 'pmid' not in df.columns:
            # Fallback: rename first col if pmid missing
            df.rename(columns={df.columns[0]: 'pmid'}, inplace=True)
        
        df = df.fillna("")
        self.documents = df.to_dict('records') 
        
        logger.info(f"Indexing {len(df)} documents...")

        # A. Generate Embeddings
        texts = [f"{row.get('title','')} {row.get('abstract','')}" for _, row in df.iterrows()]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        embeddings = np.array(embeddings).astype('float32')
        faiss.normalize_L2(embeddings) 

        # B. Build FAISS Index
        d = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(d) 
        self.faiss_index.add(embeddings)
        
        faiss.write_index(self.faiss_index, f"{Config.DATA_DIR}/faiss.index")
        with open(f"{Config.DATA_DIR}/docs.pkl", "wb") as f:
            pickle.dump(self.documents, f)
            
        logger.info("FAISS index built and saved locally.")

        # C. Bulk Index to Elasticsearch
        actions = []
        for i, row in df.iterrows():
            action = {
                "_index": Config.ES_INDEX,
                "_id": str(row['pmid']),
                "_source": {
                    "pmid": str(row['pmid']),
                    "title": row.get('title', ''),
                    "abstract": row.get('abstract', ''),
                    "authors": row.get('authors', ''),
                    "journal": row.get('journal', ''),
                    "affiliations": row.get('affiliations', ''),
                    "keywords": row.get('keywords', ''),
                    "url": row.get('url', ''),
                    "embedding": embeddings[i].tolist()
                }
            }
            actions.append(action)
        
        try:
            success, _ = helpers.bulk(self.es, actions)
            logger.info(f"Elasticsearch: Successfully indexed {success} documents.")
        except Exception as e:
            logger.error(f"Elasticsearch Indexing Failed: {e}")

    def load_index(self):
        try:
            self.faiss_index = faiss.read_index(f"{Config.DATA_DIR}/faiss.index")
            with open(f"{Config.DATA_DIR}/docs.pkl", "rb") as f:
                self.documents = pickle.load(f)
            logger.info("Loaded FAISS index from disk.")
        except Exception:
            logger.warning("No local index found.")

    def search(self, query: str, top_k=5):
        if self.faiss_index is None:
            self.load_index()
            if self.faiss_index is None: return []

        # 1. Vector Search
        query_vec = self.model.encode([query]).astype('float32')
        faiss.normalize_L2(query_vec)
        distances, indices = self.faiss_index.search(query_vec, k=20)
        
        candidate_pmids = []
        for idx in indices[0]:
            if idx < len(self.documents):
                candidate_pmids.append(str(self.documents[idx]['pmid']))

        if not candidate_pmids:
            return []

        # 2. Elasticsearch Re-ranking
        es_query = {
            "size": top_k,
            "query": {
                "bool": {
                    "must": [
                        {"terms": {"pmid": candidate_pmids}}, 
                        {"multi_match": {
                            "query": query,
                            "fields": ["title^2", "abstract", "keywords"],
                            "fuzziness": "AUTO"
                        }}
                    ]
                }
            }
        }

        try:
            response = self.es.search(index=Config.ES_INDEX, body=es_query)
            results = []
            for hit in response['hits']['hits']:
                src = hit['_source']
                # Retrieving ALL fields now
                results.append({
                    "title": src.get('title', 'No Title'),
                    "abstract": src.get('abstract', ''),
                    "url": src.get('url', ''),
                    "score": hit['_score'],
                    "journal": src.get('journal', ''),
                    "pmid": src.get('pmid', 'N/A'),
                    "authors": src.get('authors', 'Unknown'),
                    "affiliations": src.get('affiliations', '')
                })
            return results
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []

if __name__ == "__main__":
    print("--- Starting Retrieval Engine ---")
    retriever = HybridRetriever()
    retriever.create_index()
    csv_file = f"{Config.DATA_DIR}/processed_pubmed.csv"
    if os.path.exists(csv_file):
        retriever.index_data(csv_file)
        results = retriever.search("hormonal treatment for pcos")
        for r in results:
            print(f"[{r['score']:.2f}] {r['title']}")