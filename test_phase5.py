"""
Phase 5 Verification Script
Tests the RAG chain: retrieval, context building, and GPT-4 Q&A.

Prerequisites:
    - Qdrant running with sample.txt indexed (run test_phase3.py or test_phase4.py first)
    - OPENAI_API_KEY set

Usage:
    cd ~/Sites/personal/rag-agent
    source venv/bin/activate
    python test_phase5.py
"""

import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))

import config

if config.OPENAI_API_KEY == "your-api-key-here":
    print("ERROR: OPENAI_API_KEY not set.")
    print("Run: export OPENAI_API_KEY='sk-...'")
    sys.exit(1)


def ensure_data_indexed():
    """Make sure sample.txt is indexed in Qdrant."""
    print("=" * 50)
    print("0. Ensuring sample data is indexed...")
    print("=" * 50)

    from vector_store import VectorStore
    from ingestion import ingest_file

    store = VectorStore()
    files = store.get_indexed_files()

    sample_path = os.path.abspath("company_files/sample.txt")

    if sample_path not in files:
        print("   Indexing sample.txt...")
        result = ingest_file("company_files/sample.txt")
        if result:
            store.upsert_file(result)
    else:
        print("   sample.txt already indexed")

    info = store.get_collection_info()
    print(f"   Collection has {info['points_count']} points")
    print("   READY")
    return store


def test_retrieval(store):
    """Test that retrieval returns relevant chunks."""
    print("\n" + "=" * 50)
    print("1. Testing retrieval...")
    print("=" * 50)

    from rag_chain import retrieve

    query = "How much does the company reimburse for internet?"
    print(f"   Query: \"{query}\"")

    results = retrieve(query, store)
    assert len(results) > 0, "Should retrieve at least one chunk"

    for r in results:
        print(f"   Score: {r['score']:.4f} | File: {r['file_name']}")

    print("   PASSED")
    return results


def test_context_building(results):
    """Test that context is formatted correctly."""
    print("\n" + "=" * 50)
    print("2. Testing context building...")
    print("=" * 50)

    from rag_chain import build_context

    context = build_context(results)

    assert len(context) > 0, "Context should not be empty"
    assert "[Source:" in context, "Context should include source citations"

    print(f"   Context length: {len(context)} chars")
    print(f"   Preview: \"{context[:150]}...\"")
    print("   PASSED")


def test_full_qa(store):
    """Test the full ask() pipeline with multiple questions."""
    print("\n" + "=" * 50)
    print("3. Testing full Q&A pipeline...")
    print("=" * 50)

    from rag_chain import ask

    questions = [
        "How much does the company reimburse for internet costs?",
        "What are the core business hours for remote workers?",
        "What should I do if there's a security incident?",
    ]

    for q in questions:
        print(f"\n   Q: {q}")
        result = ask(q, store)

        assert result["answer"], "Should get an answer"
        assert result["sources"], "Should have sources"

        print(f"   A: {result['answer']}")
        print(f"   Sources: {[s['file_name'] for s in result['sources']]}")

    print("\n   PASSED")


def test_no_context_handling(store):
    """Test that the model handles questions outside the documents gracefully."""
    print("\n" + "=" * 50)
    print("4. Testing out-of-context question...")
    print("=" * 50)

    from rag_chain import ask

    query = "What is the capital of France?"
    print(f"   Q: {query}")

    result = ask(query, store)
    print(f"   A: {result['answer']}")

    # The model should indicate it can't answer from the documents
    print("   (Model should indicate this is outside the document scope)")
    print("   PASSED")


if __name__ == "__main__":
    try:
        store = ensure_data_indexed()
        results = test_retrieval(store)
        test_context_building(results)
        test_full_qa(store)
        test_no_context_handling(store)

        print("\n" + "=" * 50)
        print("Phase 5 PASSED — RAG chain is working!")
        print("=" * 50)

    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
