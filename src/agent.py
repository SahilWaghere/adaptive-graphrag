from typing import TypedDict, Literal, List
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from src.retriever import hybrid_retrieve
from src.graph_retriever import graph_retrieve
from src.rag import generate_answer
from dotenv import load_dotenv

load_dotenv()

# ─── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    rewritten_query: str
    retrieval_strategy: Literal["vector", "graph", "both"]
    vector_chunks: List[Document]
    graph_context: str
    critic_score: int
    retry_count: int
    final_answer: str

# ─── LLM ──────────────────────────────────────────────────────────────────────

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# ─── Nodes ────────────────────────────────────────────────────────────────────

def planner_node(state: AgentState) -> AgentState:
    print("\n[Planner] Deciding retrieval strategy...")
    prompt = ChatPromptTemplate.from_template("""
You are a retrieval planner. Given a question, decide the best retrieval strategy.

- "vector"  → factual lookups, definitions, specific details
- "graph"   → relationship questions, connections between concepts, comparisons
- "both"    → complex questions needing facts AND relationships

Reply with ONLY one word: vector, graph, or both.

Question: {query}
""")
    chain = prompt | llm
    response = chain.invoke({"query": state["query"]}).content.strip().lower()

    if response not in ["vector", "graph", "both"]:
        response = "both"

    print(f"[Planner] Strategy: {response}")
    return {**state, "retrieval_strategy": response, "rewritten_query": state["query"]}


def retriever_node(state: AgentState, vectorstore) -> AgentState:
    query = state["rewritten_query"]
    strategy = state["retrieval_strategy"]
    print(f"\n[Retriever] Running '{strategy}' retrieval for: {query}")

    vector_chunks = []
    graph_context = ""

    if strategy in ["vector", "both"]:
        vector_chunks = hybrid_retrieve(query, vectorstore)
        print(f"[Retriever] Got {len(vector_chunks)} vector chunks.")

    if strategy in ["graph", "both"]:
        graph_context = graph_retrieve(query)
        print(f"[Retriever] Graph context lines: {len(graph_context.splitlines())}")

    return {**state, "vector_chunks": vector_chunks, "graph_context": graph_context}


def critic_node(state: AgentState) -> AgentState:
    print("\n[Critic] Evaluating retrieval quality...")

    doc_context = "\n\n".join([d.page_content for d in state["vector_chunks"]])
    graph_context = state["graph_context"]

    prompt = ChatPromptTemplate.from_template("""
You are a retrieval quality critic. Score the retrieved context for answering the question.

Question: {query}

Graph context:
{graph_context}

Document context:
{doc_context}

Score from 1-5:
1 = completely irrelevant
3 = partially relevant
5 = highly relevant, sufficient to answer

Reply with ONLY a single digit (1-5).
""")
    chain = prompt | llm
    response = chain.invoke({
        "query": state["query"],
        "graph_context": graph_context or "None",
        "doc_context": doc_context or "None"
    }).content.strip()

    try:
        score = int(response[0])
    except:
        score = 3

    print(f"[Critic] Score: {score}/5")
    return {**state, "critic_score": score}


def rewriter_node(state: AgentState) -> AgentState:
    print("\n[Rewriter] Rewriting query for better retrieval...")
    prompt = ChatPromptTemplate.from_template("""
The following query did not retrieve useful results. Rewrite it to be more specific and retrieve better information.

Original query: {query}

Return ONLY the rewritten query, nothing else.
""")
    chain = prompt | llm
    rewritten = chain.invoke({"query": state["query"]}).content.strip()
    print(f"[Rewriter] New query: {rewritten}")
    return {**state, "rewritten_query": rewritten, "retry_count": state["retry_count"] + 1}


def generator_node(state: AgentState) -> AgentState:
    print("\n[Generator] Generating final answer...")
    answer = generate_answer(state["query"], state["vector_chunks"], state["graph_context"])
    return {**state, "final_answer": answer}


# ─── Routing logic ────────────────────────────────────────────────────────────

def should_retry(state: AgentState) -> Literal["rewrite", "generate"]:
    if state["critic_score"] >= 3 or state["retry_count"] >= 2:
        return "generate"
    return "rewrite"


# ─── Build graph ──────────────────────────────────────────────────────────────

def build_agent(vectorstore):
    def retriever_with_vs(state):
        return retriever_node(state, vectorstore)

    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("retriever", retriever_with_vs)
    graph.add_node("critic", critic_node)
    graph.add_node("rewriter", rewriter_node)
    graph.add_node("generator", generator_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "retriever")
    graph.add_edge("retriever", "critic")
    graph.add_conditional_edges("critic", should_retry, {
        "rewrite": "rewriter",
        "generate": "generator"
    })
    graph.add_edge("rewriter", "retriever")
    graph.add_edge("generator", END)

    return graph.compile()