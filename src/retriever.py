from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_cohere import CohereRerank
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
import os

load_dotenv()

def load_vectorstore(persist_dir="chroma_db"):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return Chroma(persist_directory=persist_dir, embedding_function=embeddings)

def reciprocal_rank_fusion(dense_results, bm25_results, k=60):
    scores = {}
    
    for rank, doc in enumerate(dense_results):
        key = doc.page_content
        scores[key] = scores.get(key, 0) + 1 / (rank + k)

    for rank, doc in enumerate(bm25_results):
        key = doc.page_content
        scores[key] = scores.get(key, 0) + 1 / (rank + k)

    all_docs = {doc.page_content: doc for doc in dense_results + bm25_results}
    sorted_keys = sorted(scores, key=scores.get, reverse=True)
    return [all_docs[key] for key in sorted_keys]

def build_bm25(vectorstore):
    all_docs = vectorstore.get()
    texts = all_docs["documents"]
    tokenized = [text.lower().split() for text in texts]
    bm25 = BM25Okapi(tokenized)
    return bm25, texts

def hybrid_retrieve(query, vectorstore, k=10, top_n=5):
    # Dense retrieval
    dense_results = vectorstore.similarity_search(query, k=k)

    # BM25 retrieval
    bm25, texts = build_bm25(vectorstore)
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    top_bm25_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)[:k]
    
    from langchain_core.documents import Document
    bm25_results = [Document(page_content=texts[i]) for i in top_bm25_indices]

    # Merge with RRF
    fused = reciprocal_rank_fusion(dense_results, bm25_results)

    # Rerank with Cohere
    from langchain_cohere import CohereRerank
    reranker = CohereRerank(model="rerank-english-v3.0", top_n=top_n)
    
    from langchain_core.documents import Document
    reranked = reranker.compress_documents(fused, query)
    
    return reranked