from med_rag_assistant.config import Config
from elasticsearch import Elasticsearch

def check_connection():
    print(f"Attempting to connect to: {Config.ES_URL}")
    print(f"User: {Config.ES_USER}")
    
    try:
        # Create the client
        es = Elasticsearch(
            Config.ES_URL,
            basic_auth=(Config.ES_USER, Config.ES_PASS),
            verify_certs=False,  # Ignore self-signed cert warnings for local dev
            ssl_show_warn=False
        )
        
        # Ping the server
        if es.ping():
            info = es.info()
            print("\n✅ SUCCESS! Connected to Elasticsearch.")
            print(f"Cluster Name: {info['cluster_name']}")
            print(f"Version: {info['version']['number']}")
        else:
            print("\n❌ Connected, but ping failed. Check server status.")
            
    except Exception as e:
        print(f"\n❌ FAILED to connect. Error:\n{e}")

if __name__ == "__main__":
    check_connection()