"""
Phase 3: Qdrant Vector Store Wrapper
Thin wrapper around qdrant-client for upserting, deleting, and searching document chunks.
"""

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

import config


class VectorStore:
    """Manages a Qdrant collection for storing and retrieving document embeddings."""

    def __init__(self):
        self.client = QdrantClient(host=config.QDRANT_HOST, port=config.QDRANT_PORT)
        self.collection_name = config.COLLECTION_NAME
        self._ensure_collection()

    def _ensure_collection(self):
        """Create the collection if it doesn't already exist."""
        collections = [c.name for c in self.client.get_collections().collections]

        if self.collection_name not in collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=config.EMBEDDING_DIMENSION,
                    distance=Distance.COSINE,
                ),
            )
            print(f"  Created Qdrant collection: {self.collection_name}")
        else:
            print(f"  Using existing Qdrant collection: {self.collection_name}")

    def upsert_file(self, ingestion_result: dict):
        """
        Index a file's chunks into Qdrant.
        First deletes any existing points for this file, then inserts the new ones.
        This handles both new files and updated files cleanly.
        """
        file_path = ingestion_result["file_path"]

        # Remove old chunks for this file
        self.delete_file(file_path)

        # Build Qdrant points
        points = []
        for i, chunk_id in enumerate(ingestion_result["ids"]):
            point = PointStruct(
                id=chunk_id,
                vector=ingestion_result["embeddings"][i],
                payload={
                    **ingestion_result["metadata"][i],
                    "text": ingestion_result["chunks"][i],
                },
            )
            points.append(point)

        # Upsert in batches of 100
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self.client.upsert(
                collection_name=self.collection_name,
                points=batch,
            )

        print(f"  Indexed {len(points)} chunks for: {file_path}")

    def delete_file(self, file_path: str):
        """Remove all points associated with a file path."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=Filter(
                must=[
                    FieldCondition(
                        key="file_path",
                        match=MatchValue(value=file_path),
                    )
                ]
            ),
        )

    def search(self, query_vector: list[float], top_k: int = None) -> list[dict]:
        """
        Search for the most relevant chunks given a query vector.
        Returns a list of dicts with 'text', 'file_path', 'file_name', 'score'.
        """
        top_k = top_k or config.TOP_K

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )

        return [
            {
                "text": point.payload.get("text", ""),
                "file_path": point.payload.get("file_path", ""),
                "file_name": point.payload.get("file_name", ""),
                "chunk_index": point.payload.get("chunk_index", 0),
                "score": point.score,
            }
            for point in results.points
        ]

    def get_collection_info(self) -> dict:
        """Return basic info about the collection (useful for debugging)."""
        info = self.client.get_collection(self.collection_name)
        return {
            "name": self.collection_name,
            "points_count": info.points_count,
            "vectors_count": info.vectors_count,
            "status": info.status.value,
        }

    def get_indexed_files(self) -> set[str]:
        """Return the set of file paths currently indexed in Qdrant."""
        files = set()
        offset = None
        limit = 100

        while True:
            results = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                offset=offset,
                with_payload=["file_path"],
            )

            points, next_offset = results

            for point in points:
                fp = point.payload.get("file_path")
                if fp:
                    files.add(fp)

            if next_offset is None:
                break
            offset = next_offset

        return files
