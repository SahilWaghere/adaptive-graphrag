from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

load_dotenv()

PROMPT_TEMPLATE = """
You are a helpful assistant. Answer the question using ONLY the context below.
If the context doesn't contain enough information, say so clearly.

Graph Context (entity relationships):
{graph_context}

Document Context (retrieved chunks):
{doc_context}

Question:
{question}

Answer:
"""

def generate_answer(query, retrieved_chunks, graph_context=""):
    doc_context = "\n\n".join([doc.page_content for doc in retrieved_chunks])

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | llm

    response = chain.invoke({
        "graph_context": graph_context or "None",
        "doc_context": doc_context,
        "question": query
    })
    return response.content