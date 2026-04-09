"""
Phase 3 Verification Script
Tests the Qdrant vector store wrapper: connection, upsert, search, delete.

Prerequisites:
    - Qdrant running: docker run -d -p 6333:6333 --name qdrant qdrant/qdrant
    - OPENAI_API_KEY set: export OPENAI_API_KEY='sk-...'

Usage:
    cd ~/Sites/personal/rag-agent
    source venv/bin/activate
    python test_phase3.py
"""

import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import config

if config.OPENAI_API_KEY == "your-api-key-here":
    print("ERROR: OPENAI_API_KEY not set.")
    print("Run: export OPENAI_API_KEY='sk-...'")
    sys.exit(1)


def test_connection():
    """Test that we can connect to Qdrant."""
    print("=" * 50)
    print("1. Testing Qdrant connection...")
    print("=" * 50)

    from vector_store import VectorStore

    store = VectorStore()
    info = store.get_collection_info()

    print(f"   Collection: {info['name']}")
    print(f"   Status: {info['status']}")
    print(f"   Points: {info['points_count']}")
    print("   PASSED")
    return store


def test_ingest_and_upsert(store):
    """Test ingesting a file and upserting to Qdrant."""
    print("\n" + "=" * 50)
    print("2. Testing ingest + upsert...")
    print("=" * 50)

    from ingestion import ingest_file

    result = ingest_file("company_files/sample.txt")
    assert result is not None, "Ingestion should succeed"

    store.upsert_file(result)

    info = store.get_collection_info()
    assert info["points_count"] > 0, "Collection should have points after upsert"

    print(f"\n   Collection now has {info['points_count']} points")
    print("   PASSED")
    return result


def test_search(store):
    """Test searching for relevant chunks."""
    print("\n" + "=" * 50)
    print("3. Testing search...")
    print("=" * 50)

    from ingestion import generate_embeddings

    query = "What is the remote work policy for internet reimbursement?"
    print(f"   Query: \"{query}\"")

    query_embedding = generate_embeddings([query])[0]
    results = store.search(query_embedding, top_k=3)

    assert len(results) > 0, "Search should return results"

    print(f"   Got {len(results)} results:\n")
    for i, r in enumerate(results):
        print(f"   Result {i + 1} (score: {r['score']:.4f}):")
        print(f"     File: {r['file_name']}")
        print(f"     Chunk {r['chunk_index']}: \"{r['text'][:120]}...\"")
        print()

    print("   PASSED")


def test_delete(store):
    """Test deleting a file's chunks from Qdrant."""
    print("=" * 50)
    print("4. Testing file deletion...")
    print("=" * 50)

    file_path = os.path.abspath("company_files/sample.txt")
    store.delete_file(file_path)

    info = store.get_collection_info()
    print(f"   Points after delete: {info['points_count']}")
    assert info["points_count"] == 0, "Collection should be empty after delete"
    print("   PASSED")


def test_get_indexed_files(store):
    """Test retrieving the list of indexed files."""
    print("\n" + "=" * 50)
    print("5. Testing indexed file listing...")
    print("=" * 50)

    # Re-ingest so we have data
    from ingestion import ingest_file
    result = ingest_file("company_files/sample.txt")
    store.upsert_file(result)

    files = store.get_indexed_files()
    assert len(files) > 0, "Should have at least one indexed file"

    print(f"   Indexed files: {files}")
    print("   PASSED")

    # Clean up
    store.delete_file(os.path.abspath("company_files/sample.txt"))


if __name__ == "__main__":
    try:
        store = test_connection()
        test_ingest_and_upsert(store)
        test_search(store)
        test_delete(store)
        test_get_indexed_files(store)

        print("\n" + "=" * 50)
        print("Phase 3 PASSED — Vector store is working!")
        print("=" * 50)

    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
