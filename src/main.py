import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingest import ingest_documents
from src.retriever import load_vectorstore, hybrid_retrieve
from src.graph_builder import build_graph
from src.graph_retriever import graph_retrieve
from src.rag import generate_answer
from src.agent import build_agent
from langchain_core.documents import Document

def main():
    print("Starting...")

    if not os.path.exists("chroma_db"):
        print("Ingesting documents...")
        ingest_documents()
    else:
        print("Vector store already exists. Skipping ingestion.")

    vectorstore = load_vectorstore()
    print("Vectorstore loaded.")

    if not os.path.exists("graph_built.flag"):
        print("Building knowledge graph...")
        all_chunks = vectorstore.get()
        chunks = [Document(page_content=t) for t in all_chunks["documents"]]
        build_graph(chunks)
        open("graph_built.flag", "w").close()
    else:
        print("Knowledge graph already built. Skipping.")

    print("Building agent...")
    agent = build_agent(vectorstore)
    print("\nAgentic GraphRAG ready. Type 'quit' to exit.\n")

    while True:
        query = input("Your question: ").strip()
        if query.lower() == "quit":
            break
        if not query:
            continue

        result = agent.invoke({
            "query": query,
            "rewritten_query": query,
            "retrieval_strategy": "both",
            "vector_chunks": [],
            "graph_context": "",
            "critic_score": 0,
            "retry_count": 0,
            "final_answer": ""
        })

        print(f"\n{'='*50}")
        print(f"Answer: {result['final_answer']}")
        print(f"Strategy used: {result['retrieval_strategy']}")
        print(f"Critic score: {result['critic_score']}/5")
        print(f"Retries: {result['retry_count']}")
        print(f"{'='*50}\n")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print("CRASHED:", e)
        traceback.print_exc()