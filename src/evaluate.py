from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from datasets import Dataset
from dotenv import load_dotenv

load_dotenv()

def run_evaluation(test_cases):
    """
    test_cases: list of dicts with keys:
        - question
        - answer
        - contexts (list of strings)
        - ground_truth
    """

    data = {
        "question":     [t["question"]     for t in test_cases],
        "answer":       [t["answer"]       for t in test_cases],
        "contexts":     [t["contexts"]     for t in test_cases],
        "ground_truth": [t["ground_truth"] for t in test_cases],
    }

    dataset = Dataset.from_dict(data)

    llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model="text-embedding-3-small"))

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
    )

    return result