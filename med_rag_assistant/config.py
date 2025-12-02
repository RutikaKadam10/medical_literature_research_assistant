import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    # PubMed Settings
    ENTREZ_EMAIL = os.getenv("ENTREZ_EMAIL", "rutikakadam2727@gmail.com")
    
    # Elasticsearch Settings
    # NOTE: We use http here because your local server is unsecured
    ES_URL = os.getenv("ES_URL", "http://localhost:9200")
    ES_USER = os.getenv("ES_USER", "elastic")
    ES_PASS = os.getenv("ES_PASSWORD", "eP9pYfW7Fz14UvO8kbYK")
    ES_INDEX = "pubmed_semantic"
    
    # Model Settings
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    
    # --- THIS WAS MISSING ---
    VECTOR_DIM = 384
    # ------------------------
    
    # Paths
    DATA_DIR = "data"
    
    @staticmethod
    def ensure_dirs():
        if not os.path.exists(Config.DATA_DIR):
            os.makedirs(Config.DATA_DIR)

# Auto-create necessary directories on import
Config.ensure_dirs()