# File path: backend/lecture_concept_map_api.py
# Run: uvicorn backend.lecture_concept_map_api:app --reload
# Env vars: NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, GROQ_API_KEY
# Install:
# pip install fastapi uvicorn python-multipart neo4j langchain langchain-core langchain-text-splitters langchain-groq pymupdf pydantic requests

from typing import List, Optional, Dict, Any
import os
import json
import uuid
import re
from dotenv import load_dotenv

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import fitz  # PyMuPDF

# LangChain & Groq
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Neo4j
from neo4j import GraphDatabase, basic_auth

load_dotenv()

# ---------- Configuration ----------
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

if not GROQ_API_KEY:
    raise RuntimeError("Missing GROQ_API_KEY environment variable.")


# ---------- Helpers ----------
def normalize_name(name: str) -> str:
    n = name.lower().strip()
    n = re.sub(r"\s+", " ", n)
    n = re.sub(r"[^\w\s]", "", n)
    return n


class ConceptNode(BaseModel):
    id: str
    name: str
    description: Optional[str]
    confidence: Optional[float]


class ConceptEdge(BaseModel):
    source: str
    target: str
    relation: Optional[str]
    confidence: Optional[float]


# ---------- Neo4j Graph Store ----------
class GraphStore:
    """Wrapper for Neo4j operations."""

    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=basic_auth(user, password))

    def close(self):
        self.driver.close()

    def save_graph(self, doc_id: str, filename: str, nodes: List[Dict], edges: List[Dict]):
        """Save nodes and relationships to Neo4j."""
        with self.driver.session() as session:
            for n in nodes:
                session.execute_write(
                    self._upsert_concept,
                    doc_id,
                    filename,
                    n["id"],
                    n["name"],
                    n.get("description"),
                    n.get("confidence", 0.0),
                )
            for e in edges:
                session.execute_write(
                    self._upsert_relation,
                    doc_id,
                    e["source"],
                    e["target"],
                    e.get("relation"),
                    e.get("confidence", 0.0),
                )

    @staticmethod
    def _upsert_concept(tx, doc_id, filename, node_id, name, description, confidence):
        tx.run(
            """
            MERGE (c:Concept {id: $id})
            SET c.name = $name,
                c.description = $description,
                c.confidence = $confidence,
                c.doc_id = $doc_id,
                c.filename = $filename
            """,
            id=node_id,
            name=name,
            description=description,
            confidence=confidence,
            doc_id=doc_id,
            filename=filename,
        )

    @staticmethod
    def _upsert_relation(tx, doc_id, src_id, tgt_id, relation, confidence):
        tx.run(
            """
            MATCH (a:Concept {id: $src_id}), (b:Concept {id: $tgt_id})
            MERGE (a)-[r:RELATED_TO {relation: coalesce($relation, 'related')}]->(b)
            SET r.confidence = $confidence,
                r.doc_id = $doc_id
            """,
            src_id=src_id,
            tgt_id=tgt_id,
            relation=relation,
            confidence=confidence,
            doc_id=doc_id,
        )

    def get_graph_for_doc(self, doc_id: str):
        """Retrieve full concept map for a document."""
        with self.driver.session() as session:
            res_nodes = session.run(
                "MATCH (c:Concept) WHERE c.doc_id = $doc_id RETURN c", doc_id=doc_id
            )
            nodes = [
                {
                    "id": c["c"]["id"],
                    "name": c["c"]["name"],
                    "description": c["c"].get("description"),
                    "confidence": c["c"].get("confidence", 0),
                }
                for c in res_nodes
            ]
            res_edges = session.run(
                """
                MATCH (a:Concept)-[r:RELATED_TO]->(b:Concept)
                WHERE r.doc_id = $doc_id
                RETURN a.id as source, b.id as target, r.relation as relation, r.confidence as confidence
                """,
                doc_id=doc_id,
            )
            edges = [dict(r) for r in res_edges]
            return {"nodes": nodes, "edges": edges}

    def search_concepts(self, q: str, limit: int = 20):
        """Search for concept nodes by name."""
        regex = f"(?i).*{re.escape(q)}.*"
        with self.driver.session() as session:
            res = session.run(
                "MATCH (c:Concept) WHERE c.name =~ $regex RETURN c LIMIT $limit",
                regex=regex,
                limit=limit,
            )
            return [
                {
                    "id": c["c"]["id"],
                    "name": c["c"]["name"],
                    "description": c["c"].get("description"),
                    "confidence": c["c"].get("confidence", 0),
                }
                for c in res
            ]


# ---------- Text Extraction ----------
def extract_text_from_pdf_bytes(pdf_bytes: bytes) -> str:
    """Extract text from PDF using PyMuPDF."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    return "\n\n".join(page.get_text("text") for page in doc)


def chunk_text(text: str, chunk_size=1500, chunk_overlap=200) -> List[str]:
    """Split text into chunks for LLM processing."""
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n"], chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)


# ---------- Groq LLM Extraction ----------
EXTRACTION_PROMPT = """
You are an expert note-taker converting lecture text into a **concept map**.

Analyze the text below between triple backticks and identify:
1. Key **concepts**
2. Clear **relationships** between them (cause–effect, part–whole, prerequisite, etc.)

Text:
```{chunk}```

Return ONLY valid JSON with two keys: "nodes" and "edges".

Format:
{{
  "nodes": [
    {{"id": "c1", "name": "Photosynthesis", "description": "Process plants use to make food", "confidence": 0.95}},
    {{"id": "c2", "name": "Chlorophyll", "description": "Pigment that absorbs sunlight", "confidence": 0.9}}
  ],
  "edges": [
    {{"source": "c1", "target": "c2", "relation": "depends on", "confidence": 0.9}},
    {{"source": "c2", "target": "c1", "relation": "enables", "confidence": 0.85}}
  ]
}}

Rules:
- Always include at least a few edges between the main concepts.
- Prefer simple relations like "is part of", "depends on", "causes", "requires".
- IDs must correspond to the nodes you list.
- Output MUST be valid JSON and nothing else.
"""



def extract_structured_from_chunk(chat_model: ChatGroq, chunk: str) -> Dict[str, Any]:
    """Send chunk to Groq LLM and return structured data with fallback parsing."""
    prompt = ChatPromptTemplate.from_template(EXTRACTION_PROMPT)
    chain = prompt | chat_model
    response = chain.invoke({"chunk": chunk})
    text = getattr(response, "content", str(response))

    # extract JSON between first '{' and last '}' robustly
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {"nodes": [], "edges": []}

    try:
        parsed = json.loads(match.group())
        # ensure keys exist
        parsed.setdefault("nodes", [])
        parsed.setdefault("edges", [])
        return parsed
    except Exception:
        return {"nodes": [], "edges": []}


# ---------- Aggregation ----------
def aggregate_extractions(extractions: List[Dict[str, Any]]):
    """Merge duplicate nodes and normalize edges."""
    name_to_id, nodes_acc, edges_acc = {}, {}, []

    for ext in extractions:
        for n in ext.get("nodes", []):
            name = n.get("name", "").strip()
            if not name:
                continue
            key = normalize_name(name)
            if key not in name_to_id:
                nid = f"n_{uuid.uuid4().hex[:8]}"
                name_to_id[key] = nid
                nodes_acc[nid] = {
                    "id": nid,
                    "name": name,
                    "description": n.get("description"),
                    "confidence": n.get("confidence", 0.0),
                }

        for e in ext.get("edges", []):
            src, tgt = e.get("source"), e.get("target")
            src_id = name_to_id.get(normalize_name(src))
            tgt_id = name_to_id.get(normalize_name(tgt))
            if src_id and tgt_id:
                edges_acc.append(
                    {
                        "source": src_id,
                        "target": tgt_id,
                        "relation": e.get("relation"),
                        "confidence": e.get("confidence", 0.0),
                    }
                )

    return list(nodes_acc.values()), edges_acc


# ---------- FastAPI ----------
app = FastAPI(title="Lecture → Concept Map API (Groq + LangChain + Neo4j)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins for now
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
graph_store = GraphStore(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)


@app.post("/upload")
async def upload(file: UploadFile = File(...), chunk_size: int = 1500, chunk_overlap: int = 200):
    """Upload PDF, extract concept map, and store it in Neo4j."""
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files supported.")

    pdf_bytes = await file.read()
    try:
        text = extract_text_from_pdf_bytes(pdf_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF extraction failed: {e}")

    chunks = chunk_text(text, chunk_size, chunk_overlap)
    if not chunks:
        raise HTTPException(status_code=400, detail="Empty or unreadable PDF.")

    chat_model = ChatGroq(api_key=GROQ_API_KEY, model=GROQ_MODEL, temperature=0.0)
    extractions = [extract_structured_from_chunk(chat_model, ch) for ch in chunks]

    nodes, edges = aggregate_extractions(extractions)
    if not nodes:
        raise HTTPException(status_code=500, detail="No concepts extracted.")

    doc_id = uuid.uuid4().hex
    graph_store.save_graph(doc_id, file.filename, nodes, edges)

    return JSONResponse({"doc_id": doc_id, "nodes": len(nodes), "edges": len(edges)})


@app.get("/map/{doc_id}")
def get_map(doc_id: str):
    """Return concept map (nodes & edges) for a document."""
    return graph_store.get_graph_for_doc(doc_id)


@app.get("/search")
def search(q: str = Query(...), limit: int = Query(20, le=100)):
    """Search for concept nodes by keyword."""
    return {"results": graph_store.search_concepts(q, limit)}


@app.on_event("shutdown")
def shutdown_event():
    graph_store.close()
