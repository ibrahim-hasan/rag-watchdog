"""
Phase 2: File Ingestion Pipeline
Handles parsing files, chunking text, and generating embeddings.
"""

import os
import hashlib
from pathlib import Path

import tiktoken
from openai import OpenAI
import PyPDF2
import docx

import config


# ─── OpenAI Client ────────────────────────────────────────
client = OpenAI(api_key=config.OPENAI_API_KEY)
tokenizer = tiktoken.encoding_for_model(config.CHAT_MODEL)


# ═══════════════════════════════════════════════════════════
# 1. FILE PARSING
# ═══════════════════════════════════════════════════════════

def parse_file(file_path: str) -> str:
    """
    Extract raw text from a file based on its extension.
    Returns empty string if the file type is unsupported or unreadable.
    """
    ext = Path(file_path).suffix.lower()

    if ext not in config.SUPPORTED_EXTENSIONS:
        return ""

    try:
        if ext == ".pdf":
            return _parse_pdf(file_path)
        elif ext == ".docx":
            return _parse_docx(file_path)
        else:
            # Plain text files (.txt, .md, .py, .js, .json, etc.)
            return _parse_text(file_path)
    except Exception as e:
        print(f"  [WARN] Could not parse {file_path}: {e}")
        return ""


def _parse_pdf(file_path: str) -> str:
    """Extract text from a PDF file."""
    text_parts = []
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n\n".join(text_parts)


def _parse_docx(file_path: str) -> str:
    """Extract text from a Word document."""
    doc = docx.Document(file_path)
    return "\n\n".join(para.text for para in doc.paragraphs if para.text.strip())


def _parse_text(file_path: str) -> str:
    """Read a plain text file."""
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


# ═══════════════════════════════════════════════════════════
# 2. CHUNKING
# ═══════════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int = None, overlap: int = None) -> list[str]:
    """
    Split text into overlapping chunks based on token count.
    Returns a list of text chunks.
    """
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP

    tokens = tokenizer.encode(text)

    if len(tokens) <= chunk_size:
        return [text] if text.strip() else []

    chunks = []
    start = 0

    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunk_text_str = tokenizer.decode(chunk_tokens)

        if chunk_text_str.strip():
            chunks.append(chunk_text_str)

        # Move forward by (chunk_size - overlap)
        start += chunk_size - overlap

    return chunks


# ═══════════════════════════════════════════════════════════
# 3. EMBEDDING
# ═══════════════════════════════════════════════════════════

def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """
    Generate embeddings for a list of text chunks using OpenAI's API.
    Batches requests for efficiency (max 100 per call).
    """
    all_embeddings = []
    batch_size = 100

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            model=config.EMBEDDING_MODEL,
            input=batch,
        )
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


# ═══════════════════════════════════════════════════════════
# 4. FULL INGESTION (parse → chunk → embed)
# ═══════════════════════════════════════════════════════════

def generate_chunk_id(file_path: str, chunk_index: int) -> str:
    """
    Generate a deterministic ID for a chunk based on file path and index.
    This lets us replace chunks when a file is updated.
    """
    raw = f"{file_path}::chunk_{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()


def ingest_file(file_path: str) -> dict | None:
    """
    Full ingestion pipeline for a single file.
    Returns a dict with chunks, embeddings, and metadata — or None if
    the file couldn't be parsed or had no content.
    """
    print(f"  Parsing: {file_path}")
    text = parse_file(file_path)

    if not text.strip():
        print(f"  [SKIP] No content in {file_path}")
        return None

    print(f"  Chunking: {len(tokenizer.encode(text))} tokens")
    chunks = chunk_text(text)

    if not chunks:
        print(f"  [SKIP] No chunks produced for {file_path}")
        return None

    print(f"  Embedding: {len(chunks)} chunks")
    embeddings = generate_embeddings(chunks)

    # Build metadata for each chunk
    file_stat = os.stat(file_path)
    metadata = []
    ids = []

    for i, chunk in enumerate(chunks):
        ids.append(generate_chunk_id(file_path, i))
        metadata.append({
            "file_path": os.path.abspath(file_path),
            "file_name": os.path.basename(file_path),
            "chunk_index": i,
            "total_chunks": len(chunks),
            "last_modified": file_stat.st_mtime,
        })

    result = {
        "file_path": os.path.abspath(file_path),
        "ids": ids,
        "chunks": chunks,
        "embeddings": embeddings,
        "metadata": metadata,
    }

    print(f"  Done: {len(chunks)} chunks ready for indexing")
    return result
