"""Riwayat CV sebagai vector di Qdrant (embedded atau server)."""
import hashlib
import threading
import uuid

from qdrant_client import QdrantClient, models

from . import config, encoder


class Store:
    def __init__(self):
        dim = encoder.encode(["tes"]).shape[1]
        self.client = (QdrantClient(url=config.QDRANT_URL) if config.QDRANT_URL
                       else QdrantClient(path=str(config.DATA_DIR / "qdrant")))
        # ganti model embedding = koleksi baru (jalankan POST /history/reindex)
        tag = hashlib.sha256((config.EMBED_MODEL + config.EMBED_PREFIX).encode()).hexdigest()[:8]
        self.collection = f"cv_{tag}_{dim}"
        self.lock = threading.Lock()  # mode embedded tidak thread-safe
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))

    def _filter(self, doc_id: str):
        return models.Filter(must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])

    def upsert(self, doc_id: str, text: str, payload: dict) -> None:
        parts = encoder.chunks(text)
        points = [
            models.PointStruct(id=str(uuid.uuid5(uuid.UUID(doc_id), str(i))), vector=v.tolist(),
                               payload=payload | {"doc_id": doc_id, "snippet": part[:300]})
            for i, (part, v) in enumerate(zip(parts, encoder.encode(parts)))
        ]
        with self.lock:
            self.client.upsert(self.collection, points)

    def search(self, query: str, limit: int = 5) -> list[dict]:
        vec = encoder.encode([query])[0].tolist()
        with self.lock:
            groups = self.client.query_points_groups(
                self.collection, query=vec, group_by="doc_id", limit=limit, group_size=1,
                with_payload=True).groups
        out = []
        for g in groups:
            payload = dict(g.hits[0].payload)
            out.append({"id": payload.pop("doc_id"), "score": round(g.hits[0].score, 4), **payload})
        return out

    def delete(self, doc_id: str) -> None:
        with self.lock:
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=self._filter(doc_id)))

    def close(self) -> None:
        self.client.close()
