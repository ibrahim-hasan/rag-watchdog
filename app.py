"""
Phase 7: Integrated FastAPI Web Server
Combines the web UI, RAG chain, and watchdog monitor into a single app.
"""

import os

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

import config
from vector_store import VectorStore
from rag_chain import ask
from watchdog_monitor import FileWatcher

# ─── App Setup ────────────────────────────────────────────
app = FastAPI(title="RAG Agent", description="Company document chatbot")
templates = Jinja2Templates(directory="templates")

# Global instances
store: VectorStore = None
watcher: FileWatcher = None


@app.on_event("startup")
def startup():
    global store, watcher

    # 1. Connect to Qdrant
    store = VectorStore()
    info = store.get_collection_info()
    print(f"[APP] Connected to Qdrant. Collection has {info['points_count']} points.")

    # 2. Initial sync — index any new/changed files, remove stale entries
    watcher = FileWatcher(store)
    watcher.initial_sync()

    # 3. Start watching for live file changes
    watcher.start()


@app.on_event("shutdown")
def shutdown():
    if watcher:
        watcher.stop()
    print("[APP] Shutdown complete.")


# ─── Routes ───────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Serve the chat interface."""
    return templates.TemplateResponse("chat.html", {"request": request})


@app.post("/chat")
async def chat(request: Request):
    """Handle a chat message and return the RAG response."""
    body = await request.json()
    query = body.get("message", "").strip()

    if not query:
        return JSONResponse(
            status_code=400,
            content={"error": "Message cannot be empty"},
        )

    try:
        result = ask(query, store)
        return JSONResponse(content={
            "answer": result["answer"],
            "sources": result["sources"],
        })
    except Exception as e:
        print(f"[APP] Error: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": "Something went wrong. Please try again."},
        )


@app.get("/status")
async def status():
    """Health check and collection info."""
    info = store.get_collection_info()
    indexed = store.get_indexed_files()
    return JSONResponse(content={
        "status": "ok",
        "collection": info,
        "indexed_files": list(indexed),
    })
