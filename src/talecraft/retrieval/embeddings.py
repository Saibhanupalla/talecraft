"""Local embeddings via sentence-transformers (bge-m3)."""

from functools import lru_cache

from talecraft.config import settings


@lru_cache
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings().embedding_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed documents. Normalized so cosine distance == dot product."""
    return _model().encode(texts, normalize_embeddings=True, show_progress_bar=False).tolist()


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
