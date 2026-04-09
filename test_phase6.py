"""
Phase 6 Verification Script
Tests the FastAPI web server endpoints.

Prerequisites:
    - Qdrant running with sample.txt indexed
    - OPENAI_API_KEY set

Usage:
    cd ~/Sites/personal/rag-agent
    source venv/bin/activate
    python test_phase6.py
"""

import os
import sys
import time
import threading

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import config

if config.OPENAI_API_KEY == "your-api-key-here":
    print("ERROR: OPENAI_API_KEY not set.")
    sys.exit(1)


def ensure_data_indexed():
    """Make sure sample.txt is indexed."""
    from vector_store import VectorStore
    from ingestion import ingest_file

    store = VectorStore()
    sample_path = os.path.abspath("company_files/sample.txt")

    if sample_path not in store.get_indexed_files():
        result = ingest_file("company_files/sample.txt")
        if result:
            store.upsert_file(result)
    return store


def test_endpoints():
    """Start the server and test all endpoints."""
    import uvicorn
    import requests

    # Start server in a background thread
    print("=" * 50)
    print("1. Starting FastAPI server...")
    print("=" * 50)

    server = uvicorn.Server(uvicorn.Config(
        "app:app", host="127.0.0.1", port=8765, log_level="warning"
    ))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    time.sleep(2)  # Wait for server to start

    base = "http://127.0.0.1:8765"

    try:
        # Test GET /
        print("\n" + "=" * 50)
        print("2. Testing GET / (chat page)...")
        print("=" * 50)
        r = requests.get(f"{base}/")
        assert r.status_code == 200, f"Expected 200, got {r.status_code}"
        assert "RAG Agent" in r.text, "Page should contain 'RAG Agent'"
        print(f"   Status: {r.status_code}")
        print(f"   Contains 'RAG Agent': True")
        print("   PASSED")

        # Test GET /status
        print("\n" + "=" * 50)
        print("3. Testing GET /status...")
        print("=" * 50)
        r = requests.get(f"{base}/status")
        assert r.status_code == 200
        data = r.json()
        print(f"   Status: {data['status']}")
        print(f"   Points: {data['collection']['points_count']}")
        print(f"   Files: {data['indexed_files']}")
        print("   PASSED")

        # Test POST /chat
        print("\n" + "=" * 50)
        print("4. Testing POST /chat...")
        print("=" * 50)
        r = requests.post(f"{base}/chat", json={
            "message": "What is the VPN policy?"
        })
        assert r.status_code == 200
        data = r.json()
        assert "answer" in data, "Response should contain 'answer'"
        print(f"   Answer: {data['answer']}")
        print(f"   Sources: {[s['file_name'] for s in data['sources']]}")
        print("   PASSED")

        # Test empty message
        print("\n" + "=" * 50)
        print("5. Testing POST /chat (empty message)...")
        print("=" * 50)
        r = requests.post(f"{base}/chat", json={"message": ""})
        assert r.status_code == 400
        print(f"   Status: {r.status_code} (correctly rejected)")
        print("   PASSED")

    finally:
        server.should_exit = True
        thread.join(timeout=3)
        print("\n   Server stopped.")


if __name__ == "__main__":
    try:
        ensure_data_indexed()
        test_endpoints()

        print("\n" + "=" * 50)
        print("Phase 6 PASSED — Web UI is working!")
        print("=" * 50)
        print("\nTo try it manually:")
        print("  python -m uvicorn app:app --reload")
        print("  Then open http://localhost:8000")

    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
