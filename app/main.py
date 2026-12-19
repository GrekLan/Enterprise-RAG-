# ============================================================
# CRITICAL: logfire MUST be configured before ALL other imports
# so that spans from all modules are captured from the start.
# ============================================================
import logfire
import os
from dotenv import load_dotenv

load_dotenv()
logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))

# Now safe to import app modules - logfire is already active
import tempfile
import uuid
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from qdrant_client.http import models as qdrant_models
from app.agents.graph import rag_agent
from app.config import settings
from app.guardrails import initialize_rails, guard
from app.ingestion.chunking.splitter import chunk_text
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.text import parse_text
from app.services.retrieval.embedding import embed_texts
from app.services.retrieval.qdrant_service import client as qdrant_client

from pydantic import BaseModel
from typing import Optional

ALLOWED_UPLOAD_EXTENSIONS = {"pdf", "html", "htm", "txt", "docx", "pptx"}


# Initialize FastAPI
app = FastAPI(title="Enterprise Agentic RAG API")


@app.on_event("startup")
def startup_event():
    initialize_rails()

class QueryRequest(BaseModel):
    q: str
    thread_id: Optional[str] = "default_user"
    
    
@app.get("/")
def home():
    return {"message": "Enterprise LangGraph RAG API is live."}


@app.get("/graph")
def get_graph_image():
    """
    Returns the Mermaid image of the agent's workflow.
    """
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Could not generate graph image: {e}"}
    
    
@app.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    source_type: str = Form("uploaded"),
):
    """
    Parse, chunk, embed, and index an uploaded document into Qdrant.
    Supported formats: PDF, HTML/HTM, TXT, DOCX, PPTX.
    """
    filename = os.path.basename(file.filename or "")
    if not filename or "." not in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    ext = filename.lower().rsplit(".", 1)[-1]
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{ext}'. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        with logfire.span("📤 Document Upload", filename=filename, size_bytes=len(contents)):
            if ext == "pdf":
                full_text = parse_pdf(tmp_path)
            elif ext in ("html", "htm"):
                full_text = parse_html(tmp_path)
            elif ext == "txt":
                full_text = parse_text(tmp_path)
            else:
                from app.ingestion.loaders.office import parse_office
                full_text = parse_office(tmp_path)

            if not full_text or not full_text.strip():
                raise HTTPException(
                    status_code=400,
                    detail=f"No readable text could be extracted from '{filename}'.",
                )

            chunks = chunk_text(full_text)
            if not chunks:
                raise HTTPException(
                    status_code=400,
                    detail=f"Document '{filename}' produced no text chunks.",
                )

            if not qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
                from app.services.retrieval.embedding import get_embedding_dim
                dim = get_embedding_dim()
                qdrant_client.create_collection(
                    collection_name=settings.QDRANT_COLLECTION,
                    vectors_config=qdrant_models.VectorParams(
                        size=dim,
                        distance=qdrant_models.Distance.COSINE,
                    ),
                )

            # Prefix chunk text with filename so semantic search & reranking match filename references
            indexed_chunks = [f"[Source: {filename}]\n{chunk}" for chunk in chunks]
            embeddings = embed_texts(indexed_chunks)
            points = [
                qdrant_models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "text": chunk_text_with_src,
                        "source": filename,
                        "source_type": source_type,
                    },
                )
                for chunk_text_with_src, vector in zip(indexed_chunks, embeddings)
            ]
            qdrant_client.upsert(
                collection_name=settings.QDRANT_COLLECTION,
                points=points,
            )

            logfire.info(f"✅ Uploaded & indexed '{filename}' ({len(points)} chunks).")
            return {
                "filename": filename,
                "chunks_indexed": len(points),
                "characters_extracted": len(full_text),
                "status": "indexed",
            }
    except HTTPException:
        raise
    except Exception as e:
        logfire.error(f"❌ Upload Failed for '{filename}': {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process '{filename}': {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.post("/query")
def query(request: QueryRequest):
    """
    Executes the LangGraph RAG flow with memory using a POST request.
    """
    q = request.q
    thread_id = request.thread_id

    initial_state = {
        "messages": [{"role": "user", "content": q}],
        "current_query": q,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }
    
    # Configuration for Memory (Thread ID)
    config = {"configurable": {"thread_id": thread_id}}
    
    try:
        # Gate 1: NeMo Guardrails — blocks off-topic, jailbreaks, and handles dialog
        rail_fired, rail_response = guard(q)
        if rail_fired:
            logfire.info(f"🛡️ Request blocked by guardrails | thread={thread_id}")
            return {
                "question": q,
                "answer": rail_response,
                "thought_process": ["Intent: Guardrails Fired", "Retrieval: Skipped"],
                "status": "Blocked by guardrails.",
                "sources": []
            }

        # Gate 2: LangGraph RAG pipeline
        # Run the graph synchronously to preserve Logfire context variables
        final_output = rag_agent.invoke(initial_state, config=config)
        
        return {
            "question": q,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents", [])
        }
    except Exception as e:
        logfire.error(f"❌ Backend Execution Failed: {e}")
        return {
            "question": q,
            "answer": "I apologize, but I encountered an internal error while processing your request. Please try again later.",
            "thought_process": ["Error encountered during execution."],
            "status": "error",
            "sources": []
        }
