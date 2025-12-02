from .retrieval import HybridRetriever
import logging

# Configure logging to just show results
logging.basicConfig(level=logging.WARNING)

def run_evaluation():
    print("\n--- 📝 Starting Retrieval Evaluation ---")
    
    # 1. Initialize the Search Engine
    try:
        retriever = HybridRetriever()
        retriever.load_index()
        if retriever.faiss_index is None:
            print("❌ Error: Index not found. Please run ingestion/retrieval first.")
            return
    except Exception as e:
        print(f"❌ Error loading system: {e}")
        return

    # 2. Define the "Pop Quiz"
    # (Questions based on the data we know you indexed)
    test_set = [
        {
            "query": "treatment for PCOS",
            "expected_keyword": "polycystic ovary", 
        },
        {
            "query": "Does peppermint help menstrual pain?",
            "expected_keyword": "peppermint", 
        },
        {
            "query": "pain management in endometriosis",
            "expected_keyword": "endometriosis", 
        },
        {
            "query": "menstrual migraine burden",
            "expected_keyword": "migraine", 
        },
        {
            "query": "impact of toxic shock syndrome",
            "expected_keyword": "toxic shock", 
        }
    ]

    hits = 0
    mrr_sum = 0
    
    print(f"Testing {len(test_set)} queries...\n")

    # 3. Run the Test
    for i, item in enumerate(test_set):
        query = item["query"]
        expected = item["expected_keyword"].lower()
        
        print(f"Q{i+1}: '{query}' (Looking for: '{expected}')")
        
        # Run Search
        results = retriever.search(query, top_k=5)
        
        found_at_rank = None
        
        for rank, res in enumerate(results):
            # Check if our expected keyword is in the Title or Abstract
            title_match = expected in res['title'].lower()
            abstract_match = expected in res['abstract'].lower()
            
            if title_match or abstract_match:
                found_at_rank = rank + 1 # Rank starts at 1
                match_type = "Title" if title_match else "Abstract"
                print(f"   ✅ Found in {match_type} at Rank #{found_at_rank}")
                print(f"      Paper: {res['title'][:80]}...")
                break
        
        if found_at_rank:
            hits += 1
            mrr_sum += (1.0 / found_at_rank) # 1st place=1.0, 2nd=0.5, etc.
        else:
            print(f"   ❌ Failed to find relevant paper in top 5.")
        
        print("-" * 40)

    # 4. Calculate Final Scores
    if len(test_set) > 0:
        hit_rate = hits / len(test_set)
        mrr_score = mrr_sum / len(test_set)
    else:
        hit_rate = 0
        mrr_score = 0
    
    print("\n" + "="*40)
    print(f"📊 FINAL REPORT CARD")
    print(f"Questions Asked: {len(test_set)}")
    print(f"Successes:       {hits}")
    print("-" * 20)
    print(f"🎯 Hit Rate (Recall): {hit_rate*100:.1f}%")
    print(f"🏆 MRR Score:         {mrr_score:.2f} / 1.0")
    print("="*40)
    
    if hit_rate < 0.7:
        print("⚠️  Warning: Retrieval quality is low.")
    else:
        print("🚀 Excellent! Your search engine is reliable.")

if __name__ == "__main__":
    run_evaluation()