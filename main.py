from sentence_transformers import SentenceTransformer
from vector_store import VectorStore
from generator import RAGGenerator

def main():
    print("--- RAG System Initialization ---")
    
    # 1. Components Setup
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    vs = VectorStore()
    llm = RAGGenerator(model_name="llama3.2") # Ensure this model matches your Ollama library

    # 2. Knowledge Ingestion
    print("Indexing knowledge base...")
    corpus = [
        "The 'Project Apollo' was a secret initiative to build a quantum computer in 1995.",
        "The project failed because of overheating issues in the containment unit.",
        "Dr. Eleanor Vance was the lead scientist on Project Apollo.",
        "The containment unit required a temperature of absolute zero, which was impossible to maintain."
    ]
    
    embeddings = embedder.encode(corpus)
    vs.add_documents(embeddings, corpus)
    print(f"Indexed {len(corpus)} documents.")

    # 3. Interactive Loop
    while True:
        print("\n" + "="*50)
        user_query = input("Ask a question (or 'exit'): ")
        if user_query.lower() == 'exit':
            break
            
        # Retrieve
        print("🔍 Searching...")
        query_vec = embedder.encode([user_query])[0]
        results = vs.search(query_vec, k=2)
        retrieved_texts = [text for score, text in results]
        print(f"📄 Retrieved context: {retrieved_texts}")

        print("🤖 Generating answer...")
        answer = llm.generate(user_query, retrieved_texts)
        print(f"\n✅ ANSWER:\n{answer}")

if __name__ == "__main__":
    main()