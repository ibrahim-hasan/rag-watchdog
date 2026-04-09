# RAG Watchdog

A real-time Retrieval-Augmented Generation (RAG) system that watches a directory for file changes and automatically indexes documents into a vector store. Ask questions about your company documents through a web chat interface — answers are grounded in the actual file contents.

## How It Works

1. **File Watching** — A watchdog monitor watches `./company_files/` for creates, edits, deletes, and moves.
2. **Ingestion Pipeline** — Changed files are parsed, chunked by token count, and embedded via OpenAI's `text-embedding-3-small`.
3. **Vector Storage** — Chunks are stored in Qdrant with metadata (file path, chunk index, modification time).
4. **RAG Query** — User questions are embedded, matched against stored chunks via cosine similarity, and the top results are sent as context to GPT-4.
5. **Web UI** — A FastAPI server serves a minimal chat interface at `http://localhost:8000`.

## Supported File Types

`.txt` `.md` `.pdf` `.docx` `.py` `.js` `.ts` `.json` `.yaml` `.yml` `.csv` `.html` `.css` `.xml` `.log` `.cfg` `.ini` `.toml`

## Prerequisites

- Python 3.11+
- Docker (for Qdrant)
- OpenAI API key

## Setup

```bash
# 1. Start Qdrant
docker run -d -p 6333:6333 --name qdrant qdrant/qdrant

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your OpenAI API key
export OPENAI_API_KEY='sk-...'

# 5. Add documents to the watch directory
cp your-docs/* company_files/

# 6. Run the application
python main.py
```

The app starts at [http://localhost:8000](http://localhost:8000). A status endpoint is available at `/status`.

## Project Structure

```
.
├── main.py              # Entry point — preflight checks + uvicorn launch
├── app.py               # FastAPI server (routes, startup/shutdown lifecycle)
├── config.py            # All configuration (OpenAI, Qdrant, chunking params)
├── ingestion.py         # File parsing, token-based chunking, embedding
├── vector_store.py      # Qdrant wrapper (upsert, delete, search, sync)
├── watchdog_monitor.py  # File system watcher with debounced ingestion
├── rag_chain.py         # Retrieve → build context → call GPT-4
├── templates/
│   └── chat.html        # Web chat interface
├── company_files/       # Watched directory (put your docs here)
├── requirements.txt
└── test_phase*.py       # Phase-by-phase test files
```

## Configuration

All settings are in `config.py` and can be overridden via environment variables:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | Required. Your OpenAI API key |
| `QDRANT_HOST` | `localhost` | Qdrant server host |
| `QDRANT_PORT` | `6333` | Qdrant server port |
| `WATCH_DIRECTORY` | `./company_files` | Directory to watch for documents |

## License

MIT
