"""
RAG Agent — Main Entry Point

Starts the full system:
  1. Connects to Qdrant
  2. Syncs existing company files into the vector store
  3. Starts the watchdog to monitor for file changes
  4. Launches the web UI at http://localhost:8000

Usage:
    cd ~/Sites/personal/rag-agent
    source venv/bin/activate
    export OPENAI_API_KEY='sk-...'
    python main.py

Prerequisites:
    - Docker running with Qdrant: docker run -d -p 6333:6333 --name qdrant qdrant/qdrant
    - OpenAI API key set as environment variable
    - Company files in ./company_files/
"""

import os
import sys

import uvicorn

import config


def preflight_checks():
    """Verify everything is ready before starting."""
    print("=" * 50)
    print("  RAG Agent — Preflight Checks")
    print("=" * 50)

    # Check API key
    if config.OPENAI_API_KEY == "your-api-key-here":
        print("\n  ERROR: OPENAI_API_KEY not set.")
        print("  Run: export OPENAI_API_KEY='sk-...'")
        sys.exit(1)
    print("  OpenAI API key: set")

    # Check Qdrant connection
    try:
        from qdrant_client import QdrantClient
        client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
        client.get_collections()
        print(f"  Qdrant: connected ({config.QDRANT_HOST}:{config.QDRANT_PORT})")
    except Exception as e:
        print(f"\n  ERROR: Cannot connect to Qdrant at {config.QDRANT_HOST}:{config.QDRANT_PORT}")
        print(f"  {e}")
        print("\n  Start Qdrant with:")
        print("    docker run -d -p 6333:6333 --name qdrant qdrant/qdrant")
        sys.exit(1)

    # Check watch directory
    watch_dir = os.path.abspath(config.WATCH_DIRECTORY)
    if not os.path.isdir(watch_dir):
        os.makedirs(watch_dir)
        print(f"  Watch directory: created {watch_dir}")
    else:
        file_count = sum(1 for _, _, files in os.walk(watch_dir) for f in files)
        print(f"  Watch directory: {watch_dir} ({file_count} files)")

    print("=" * 50)
    print()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    preflight_checks()

    print("Starting RAG Agent...")
    print("  Web UI:    http://localhost:8000")
    print("  Status:    http://localhost:8000/status")
    print(f"  Watching:  {os.path.abspath(config.WATCH_DIRECTORY)}")
    print()
    print("Press Ctrl+C to stop.\n")

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
