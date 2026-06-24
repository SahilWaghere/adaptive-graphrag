import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retriever import load_vectorstore, hybrid_retrieve
from src.graph_retriever import graph_retrieve
from src.rag import generate_answer
from src.agent import build_agent
from src.evaluate import run_evaluation

# ── Test questions with ground truth answers ──────────────────────────────────
TEST_CASES = [
    {
        "question": "What is self-attention in transformers?",
        "ground_truth": "Self-attention computes query, key, and value vectors for each token and uses dot product scores passed through softmax to dynamically focus on relevant parts of the input."
    },
    {
        "question": "How does RAG reduce hallucinations?",
        "ground_truth": "RAG retrieves relevant documents at inference time and provides them as context to the LLM, grounding responses in real information instead of relying on the model's parametric memory."
    },
    {
        "question": "What is the difference between BERT and GPT?",
        "ground_truth": "BERT is bidirectional and trained to predict masked tokens, making it strong at understanding tasks. GPT predicts tokens left to right and is designed for text generation."
    },
    {
        "question": "What is a vector database?",
        "ground_truth": "A vector database stores text as high-dimensional numerical embeddings and allows similarity search using metrics like cosine similarity to find semantically related content."
    },
    {
        "question": "What is fine-tuning and what is LoRA?",
        "ground_truth": "Fine-tuning continues training a pre-trained model on task-specific data. LoRA is a parameter-efficient fine-tuning method that updates only a small fraction of parameters using low-rank matrices."
    },
]

def main():
    print("Loading system...")
    vectorstore = load_vectorstore()
    agent = build_agent(vectorstore)

    print(f"Running {len(TEST_CASES)} test cases...\n")

    evaluated_cases = []

    for i, tc in enumerate(TEST_CASES):
        print(f"[{i+1}/{len(TEST_CASES)}] {tc['question']}")

        result = agent.invoke({
            "query": tc["question"],
            "rewritten_query": tc["question"],
            "retrieval_strategy": "both",
            "vector_chunks": [],
            "graph_context": "",
            "critic_score": 0,
            "retry_count": 0,
            "final_answer": ""
        })

        contexts = [doc.page_content for doc in result["vector_chunks"]]
        if result["graph_context"] and result["graph_context"] != "No graph data found for this query.":
            contexts.append(result["graph_context"])

        evaluated_cases.append({
            "question":     tc["question"],
            "answer":       result["final_answer"],
            "contexts":     contexts,
            "ground_truth": tc["ground_truth"]
        })

        print(f"    Strategy: {result['retrieval_strategy']} | Critic: {result['critic_score']}/5 | Retries: {result['retry_count']}")

    print("\nRunning RAGAS evaluation...")
    scores = run_evaluation(evaluated_cases)

    print("\n" + "="*50)
    print("RAGAS EVALUATION RESULTS")
    print("="*50)
    df = scores.to_pandas()
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    for metric in metrics:
        if metric in df.columns:
            avg = df[metric].mean()
            print(f"{metric:<25} {avg:.4f}")
    print("="*50)
    print("\nPer-question breakdown:")
available_cols = [m for m in metrics if m in df.columns]
for i, row in df.iterrows():
    print(f"\nQ{i+1}: {evaluated_cases[i]['question']}")
    for m in available_cols:
        print(f"     {m:<25} {row[m]:.4f}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback
        print("CRASHED:", e)
        traceback.print_exc()