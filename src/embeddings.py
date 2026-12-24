import numpy as np

from .config import EMBEDDING_MODEL


class Embedder:
    def __init__(self, model_name: str = EMBEDDING_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def _encode(self, texts: list[str]) -> np.ndarray:
        # Vecteurs normalisés : le produit scalaire est alors la similarité cosinus.
        vectors = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")

    # Les modèles E5 attendent les préfixes « passage: » et « query: ».
    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode([f"passage: {t}" for t in texts])

    def embed_query(self, question: str) -> np.ndarray:
        return self._encode([f"query: {question}"])
