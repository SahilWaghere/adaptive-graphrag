from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from neo4j import GraphDatabase
from dotenv import load_dotenv
from langchain_chroma import Chroma
import os

load_dotenv()

ENTITY_EXTRACT_PROMPT = """
Extract the key entities (concepts, models, people, techniques) from this question.
Return ONLY a comma-separated list of entity names, nothing else.

Question: {question}
"""

def extract_query_entities(question):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_template(ENTITY_EXTRACT_PROMPT)
    chain = prompt | llm
    response = chain.invoke({"question": question})
    entities = [e.strip() for e in response.content.split(",")]
    return entities

def graph_retrieve(question):
    entities = extract_query_entities(question)
    print(f"Graph search entities: {entities}")

    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))
    )

    results = []
    with driver.session() as session:
        for entity in entities:
            # Find entity and its 2-hop neighborhood
            result = session.run("""
                MATCH (e:Entity)
                WHERE toLower(e.name) CONTAINS toLower($name)
                OPTIONAL MATCH (e)-[r1]-(neighbor)
                OPTIONAL MATCH (neighbor)-[r2]-(neighbor2)
                RETURN e.name as entity, 
                       type(r1) as relation,
                       neighbor.name as neighbor,
                       type(r2) as relation2,
                       neighbor2.name as neighbor2
                LIMIT 20
            """, name=entity)

            for record in result:
                if record["entity"]:
                    line = f"{record['entity']}"
                    if record["relation"] and record["neighbor"]:
                        line += f" --[{record['relation']}]--> {record['neighbor']}"
                    if record["relation2"] and record["neighbor2"]:
                        line += f" --[{record['relation2']}]--> {record['neighbor2']}"
                    results.append(line)

    driver.close()

    if not results:
        return "No graph data found for this query."
    
    return "\n".join(set(results))