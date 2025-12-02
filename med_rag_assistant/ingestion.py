import pandas as pd
from Bio import Entrez
from datetime import datetime
import time
import re
import logging
from langdetect import detect, DetectorFactory
from .config import Config

# Configure Logger
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DetectorFactory.seed = 0

class PubMedPipeline:
    """
    Handles fetching data from PubMed and cleaning it for indexing.
    """
    def __init__(self):
        Entrez.email = Config.ENTREZ_EMAIL

    def fetch_data(self, topic: str, start_date: str, max_results: int = 1000) -> pd.DataFrame:
        """
        Fetches articles from PubMed based on a query.
        """
        end_date = datetime.now().strftime('%Y/%m/%d')
        query = f'{topic}[Title/Abstract] AND ({start_date}[Date - Publication] : {end_date}[Date - Publication])'
        
        logger.info(f"Searching PubMed for: {query}")
        
        try:
            handle = Entrez.esearch(db='pubmed', retmax=max_results, term=query)
            record = Entrez.read(handle)
            id_list = record['IdList']
            logger.info(f"Found {len(id_list)} IDs.")
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return pd.DataFrame()

        if not id_list:
            return pd.DataFrame()

        # Fetch details in batches
        batch_size = 200
        data = []
        
        for i in range(0, len(id_list), batch_size):
            batch_ids = id_list[i:i+batch_size]
            try:
                handle = Entrez.efetch(db='pubmed', id=batch_ids, retmode='xml')
                records = Entrez.read(handle)
                data.extend(self._parse_records(records))
            except Exception as e:
                logger.error(f"Batch failed: {e}")
            time.sleep(0.5) # Rate limiting

        df = pd.DataFrame(data)
        logger.info(f"Fetched {len(df)} raw records.")
        return df

    def _parse_records(self, records):
        """Helper to parse XML records into a list of dicts."""
        parsed = []
        for article in records['PubmedArticle']:
            try:
                citation = article['MedlineCitation']
                pmid = str(citation['PMID'])
                
                art_data = citation['Article']
                title = art_data.get('ArticleTitle', '')
                journal = art_data.get('Journal', {}).get('Title', '')
                
                abstract_list = art_data.get('Abstract', {}).get('AbstractText', [])
                abstract = " ".join(abstract_list) if isinstance(abstract_list, list) else str(abstract_list)
                
                # Authors
                author_list = art_data.get('AuthorList', [])
                authors = ", ".join([f"{a.get('LastName','')} {a.get('ForeName','')}" for a in author_list])
                
                # Affiliations
                affil = "Not specified"
                if author_list and 'AffiliationInfo' in author_list[0] and author_list[0]['AffiliationInfo']:
                    affil = author_list[0]['AffiliationInfo'][0]['Affiliation']

                # Keywords
                keywords = []
                if 'MeshHeadingList' in citation:
                    keywords = [m['DescriptorName'] for m in citation['MeshHeadingList']]
                
                parsed.append({
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract,
                    "authors": authors,
                    "journal": journal,
                    "affiliations": affil,
                    "keywords": ", ".join(keywords),
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                })
            except Exception:
                continue
        return parsed

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies cleaning: deduplication, HTML removal, imputation.
        """
        if df.empty: return df
        logger.info("Starting cleaning process...")
        
        # 1. Clean Text (HTML tags)
        def remove_html(text):
            return re.sub(r'<.*?>', '', str(text))
        
        df['title'] = df['title'].apply(remove_html)
        df['abstract'] = df['abstract'].apply(remove_html)
        
        # 2. Deduplicate
        df.drop_duplicates(subset='pmid', keep='first', inplace=True)
        
        # 3. Filter Non-English
        def is_english(text):
            try:
                # Require at least 20 chars to avoid false positives
                return len(text) > 20 and detect(text) == 'en'
            except:
                return False
        
        df = df[df['abstract'].apply(is_english)]
        
        # 4. Impute Missing (Simplified Logic)
        df['affiliations'] = df['affiliations'].fillna("Unknown")
        df['keywords'] = df['keywords'].fillna("")
        
        # Keyword Imputation
        missing_mask = df['keywords'] == ""
        if missing_mask.any():
            logger.info(f"Imputing keywords for {missing_mask.sum()} rows...")
            df.loc[missing_mask, 'keywords'] = df.loc[missing_mask].apply(
                lambda row: self._extract_keywords(row['title'] + " " + row['abstract']), axis=1
            )

        logger.info(f"Cleaning complete. {len(df)} records remain.")
        return df

    def _extract_keywords(self, text):
        text = text.lower()
        terms = ['menstruation', 'pcos', 'endometriosis', 'hormone', 'fertility', 'pain', 'treatment']
        found = [t for t in terms if t in text]
        return ", ".join(found) if found else "General"

if __name__ == "__main__":
    # Test Run
    pipeline = PubMedPipeline()
    print("Testing Pipeline...")
    raw_df = pipeline.fetch_data("menstruation", "2024/01/01", max_results=10)
    clean_df = pipeline.clean_data(raw_df)
    
    print("\n--- Top 3 Results ---")
    print(clean_df[['title', 'keywords']].head(3))
    
    # Save to data folder
    output_path = f"{Config.DATA_DIR}/processed_pubmed.csv"
    clean_df.to_csv(output_path, index=False)
    print(f"\nSaved to {output_path}")