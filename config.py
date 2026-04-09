import os

# ─── OpenAI ───────────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
CHAT_MODEL = "gpt-4"

# ─── Qdrant ───────────────────────────────────────────────
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = "company_docs"

# ─── Watchdog ─────────────────────────────────────────────
WATCH_DIRECTORY = os.getenv("WATCH_DIRECTORY", "./company_files")
SUPPORTED_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".json", ".yaml", ".yml",
    ".csv", ".html", ".css", ".xml", ".log", ".cfg", ".ini", ".toml",
    ".pdf", ".docx",
}

# ─── Chunking ─────────────────────────────────────────────
CHUNK_SIZE = 500       # tokens per chunk
CHUNK_OVERLAP = 50     # overlap between consecutive chunks

# ─── RAG ──────────────────────────────────────────────────
TOP_K = 5              # number of chunks to retrieve per query
