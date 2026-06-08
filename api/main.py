"""
FastAPI Backend for the Autonomous Multi-Agent Research Assistant.
Provides REST endpoints for query processing, history, and health checks.
Runs entirely offline - no external API keys required.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
from datetime import datetime
import os

from core.vectorstore import load_documents
from core.ml_models import classify_query
from agents.crew import run_pipeline


HISTORY_FILE = "data/history.txt"


# --- Startup / Shutdown ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[Startup] Loading ChromaDB documents...")
    load_documents()
    print("[Startup] ML models ready.")
    print("[Startup] Local LLM will load on first query.")
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(HISTORY_FILE):
        open(HISTORY_FILE, "w").close()
    yield
    print("[Shutdown] Shutting down.")


app = FastAPI(
    title="Autonomous Multi Agent Research Assistant",
    description="A fully offline multi-agent pipeline using local HuggingFace models.",
    version="2.0.0",
    lifespan=lifespan,
)

# Add CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request / Response Models ---
class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    query: str
    category: str
    category_confidence: float
    plan: str
    context: str
    research_summary: str
    final_answer: str
    verdict: str
    is_reliable: bool
    reliability_confidence: float
    reliability_label: str
    timestamp: str


# --- Endpoints ---
@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Research Assistant API is running (fully offline)."}


@app.post("/query", response_model=QueryResponse)
def handle_query(request: QueryRequest):
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # Classify query using ML model
    category, cat_confidence = classify_query(query)

    # Run full agent pipeline (all local)
    result = run_pipeline(query=query, category=category)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Save to history
    try:
        with open(HISTORY_FILE, "a", encoding="utf-8") as f:
            f.write(
                f"[{timestamp}] QUERY: {query} | "
                f"CATEGORY: {category} ({cat_confidence:.1f}%) | "
                f"RELIABLE: {result['is_reliable']} ({result['reliability_confidence']:.1f}%) | "
                f"ANSWER: {result['final_answer'][:200].replace(chr(10), ' ')}\n"
            )
    except Exception as e:
        print(f"[Warning] Could not write to history: {e}")

    return QueryResponse(
        query=query,
        category=category,
        category_confidence=cat_confidence,
        plan=result["plan"],
        context=result["context"],
        research_summary=result["research_summary"],
        final_answer=result["final_answer"],
        verdict=result["verdict"],
        is_reliable=result["is_reliable"],
        reliability_confidence=result["reliability_confidence"],
        reliability_label=result["reliability_label"],
        timestamp=timestamp,
    )


@app.get("/history")
def get_history():
    if not os.path.exists(HISTORY_FILE):
        return {"history": []}
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
        last_20 = [line.strip() for line in lines[-20:] if line.strip()]
        return {"history": last_20}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not read history: {e}")
