from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from neo4j import GraphDatabase
from dotenv import load_dotenv
import os
import json
import re

load_dotenv()

EXTRACTION_PROMPT = """
You are a knowledge graph builder. Extract entities and relationships from the text below.

Return ONLY a valid JSON object in this exact format, nothing else:
{{
  "entities": [
    {{"id": "unique_id", "name": "Entity Name", "type": "concept|person|model|technique|paper"}}
  ],
  "relationships": [
    {{"source": "entity_id", "target": "entity_id", "relation": "RELATION_TYPE"}}
  ]
}}

Rules:
- Keep entity names short and clean
- Relation types must be uppercase with underscores e.g. INTRODUCED_BY, BASED_ON, USED_IN, PART_OF, IMPROVES
- Only include clear, factual relationships from the text
- Maximum 8 entities and 8 relationships per chunk

Text:
{text}
"""

def extract_graph_data(text):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    prompt = ChatPromptTemplate.from_template(EXTRACTION_PROMPT)
    chain = prompt | llm
    response = chain.invoke({"text": text})
    try:
        raw = response.content.strip()
        raw = re.sub(r"```json|```", "", raw).strip()
        return json.loads(raw)
    except json.JSONDecodeError:
        print(f"Failed to parse: {response.content[:100]}")
        return {"entities": [], "relationships": []}

def run_with_retry(driver, query, params={}, retries=3):
    for attempt in range(retries):
        try:
            with driver.session() as session:
                session.run(query, **params)
            return
        except Exception as e:
            if attempt < retries - 1:
                print(f"Retrying ({attempt+1}/{retries})...")
            else:
                print(f"Failed after {retries} attempts: {e}")

def build_graph(chunks):
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
        max_connection_lifetime=200,
        keep_alive=True
    )

    with driver.session() as session:
        session.run("MATCH (n) DETACH DELETE n")
    print("Cleared existing graph.")

    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i+1}/{len(chunks)}...")

        data = extract_graph_data(chunk.page_content)

        # Prefix IDs with chunk index to avoid collisions across chunks
        for entity in data.get("entities", []):
            unique_id = f"c{i}_{entity['id']}"
            run_with_retry(driver, """
                MERGE (e:Entity {id: $id})
                SET e.name = $name, e.type = $type
            """, {"id": unique_id, "name": entity["name"], "type": entity["type"]})

        for rel in data.get("relationships", []):
            unique_source = f"c{i}_{rel['source']}"
            unique_target = f"c{i}_{rel['target']}"
            run_with_retry(driver, f"""
                MATCH (a:Entity {{id: $source}})
                MATCH (b:Entity {{id: $target}})
                MERGE (a)-[:{rel['relation']}]->(b)
            """, {"source": unique_source, "target": unique_target})

    driver.close()
    print("Knowledge graph built successfully.")