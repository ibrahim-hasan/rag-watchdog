"""
Phase 2 Verification Script
Tests file parsing, chunking, and embedding generation.

Usage:
    cd ~/Sites/personal/rag-agent
    python test_phase2.py
"""

import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))


def test_parsing():
    """Test that we can parse the sample file."""
    print("=" * 50)
    print("1. Testing file parsing...")
    print("=" * 50)

    from ingestion import parse_file

    text = parse_file("company_files/sample.txt")

    assert len(text) > 0, "Parsed text should not be empty"
    assert "Remote Work" in text, "Parsed text should contain expected content"

    print(f"   Parsed {len(text)} characters")
    print(f"   First 100 chars: {text[:100]}...")
    print("   PASSED")
    return text


def test_chunking(text):
    """Test that chunking splits text correctly."""
    print("\n" + "=" * 50)
    print("2. Testing chunking...")
    print("=" * 50)

    from ingestion import chunk_text, tokenizer

    total_tokens = len(tokenizer.encode(text))
    print(f"   Total tokens in text: {total_tokens}")

    chunks = chunk_text(text)

    assert len(chunks) > 0, "Should produce at least one chunk"

    print(f"   Produced {len(chunks)} chunks:")
    for i, chunk in enumerate(chunks):
        tokens = len(tokenizer.encode(chunk))
        print(f"     Chunk {i}: {tokens} tokens, starts with: \"{chunk[:60]}...\"")

    # If text is small enough for one chunk, that's fine
    if total_tokens > 500:
        assert len(chunks) > 1, "Long text should produce multiple chunks"
        print("   Multi-chunk splitting verified")

    print("   PASSED")
    return chunks


def test_embedding(chunks):
    """Test that we can generate embeddings via OpenAI."""
    print("\n" + "=" * 50)
    print("3. Testing embedding generation...")
    print("=" * 50)

    import config
    if config.OPENAI_API_KEY == "your-api-key-here":
        print("   SKIPPED — OPENAI_API_KEY not set")
        print("   Set it with: export OPENAI_API_KEY='sk-...'")
        return None

    from ingestion import generate_embeddings

    # Test with just the first chunk to save API costs
    test_chunks = chunks[:1]
    embeddings = generate_embeddings(test_chunks)

    assert len(embeddings) == 1, "Should get one embedding back"
    assert len(embeddings[0]) == config.EMBEDDING_DIMENSION, \
        f"Embedding should have {config.EMBEDDING_DIMENSION} dimensions"

    print(f"   Got embedding with {len(embeddings[0])} dimensions")
    print(f"   First 5 values: {embeddings[0][:5]}")
    print("   PASSED")
    return embeddings


def test_full_ingestion():
    """Test the full ingest_file pipeline."""
    print("\n" + "=" * 50)
    print("4. Testing full ingestion pipeline...")
    print("=" * 50)

    import config
    if config.OPENAI_API_KEY == "your-api-key-here":
        print("   SKIPPED — OPENAI_API_KEY not set")
        return None

    from ingestion import ingest_file

    result = ingest_file("company_files/sample.txt")

    assert result is not None, "Ingestion should return a result"
    assert len(result["ids"]) == len(result["chunks"]), "IDs and chunks should match"
    assert len(result["embeddings"]) == len(result["chunks"]), "Embeddings and chunks should match"
    assert len(result["metadata"]) == len(result["chunks"]), "Metadata and chunks should match"

    print(f"\n   Summary:")
    print(f"     File: {result['file_path']}")
    print(f"     Chunks: {len(result['chunks'])}")
    print(f"     IDs: {result['ids'][:3]}...")
    print(f"     Metadata sample: {result['metadata'][0]}")
    print("   PASSED")
    return result


def test_unsupported_file():
    """Test that unsupported files return empty string."""
    print("\n" + "=" * 50)
    print("5. Testing unsupported file handling...")
    print("=" * 50)

    from ingestion import parse_file

    result = parse_file("company_files/fake.xyz")
    assert result == "", "Unsupported extension should return empty string"
    print("   Unsupported extension handled correctly")
    print("   PASSED")


if __name__ == "__main__":
    try:
        text = test_parsing()
        chunks = test_chunking(text)
        test_embedding(chunks)
        test_full_ingestion()
        test_unsupported_file()

        print("\n" + "=" * 50)
        print("Phase 2 PASSED — Ingestion pipeline is working!")
        print("=" * 50)

    except Exception as e:
        print(f"\nFAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
