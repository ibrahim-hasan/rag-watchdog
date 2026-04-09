"""
Phase 5: RAG Chain
Retrieves relevant chunks from Qdrant and assembles a prompt for GPT-4.
"""

from openai import OpenAI

import config
from ingestion import generate_embeddings
from vector_store import VectorStore


client = OpenAI(api_key=config.OPENAI_API_KEY)

SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions about company documents.

Rules:
- Use ONLY the provided context to answer the question.
- If the context does not contain enough information, say so clearly.
- Cite the source file name when referencing information.
- Be concise and direct.
"""


def retrieve(query: str, store: VectorStore, top_k: int = None) -> list[dict]:
    """
    Embed the query and retrieve the most relevant chunks from Qdrant.
    """
    query_embedding = generate_embeddings([query])[0]
    results = store.search(query_embedding, top_k=top_k)
    return results


def build_context(results: list[dict]) -> str:
    """
    Format retrieved chunks into a context block for the prompt.
    """
    if not results:
        return "No relevant documents found."

    context_parts = []
    for i, r in enumerate(results, 1):
        context_parts.append(
            f"[Source: {r['file_name']}]\n{r['text']}"
        )

    return "\n\n---\n\n".join(context_parts)


def ask(query: str, store: VectorStore, top_k: int = None) -> dict:
    """
    Full RAG pipeline: retrieve context → build prompt → call GPT-4.

    Returns a dict with:
        - answer: the model's response
        - sources: list of source file names and scores
        - context: the raw context sent to the model
    """
    # 1. Retrieve relevant chunks
    results = retrieve(query, store, top_k=top_k)

    # 2. Build context string
    context = build_context(results)

    # 3. Assemble the user message
    user_message = f"""Context:
---
{context}
---

Question: {query}"""

    # 4. Call GPT-4
    response = client.chat.completions.create(
        model=config.CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        max_tokens=1024,
    )

    answer = response.choices[0].message.content

    # 5. Collect source info
    sources = []
    seen = set()
    for r in results:
        if r["file_name"] not in seen:
            sources.append({
                "file_name": r["file_name"],
                "file_path": r["file_path"],
                "score": r["score"],
            })
            seen.add(r["file_name"])

    return {
        "answer": answer,
        "sources": sources,
        "context": context,
    }
