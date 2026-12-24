import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from .config import EMBEDDING_MODEL, INDEX_DIR
from .text_splitter import Chunk


class VectorStore:
    def __init__(self, index, chunks: list[Chunk]):
        self.index = index
        self.chunks = chunks

    @classmethod
    def build(cls, chunks: list[Chunk], vectors: np.ndarray) -> "VectorStore":
        index = faiss.IndexFlatIP(vectors.shape[1])   # recherche exacte, petit corpus
        index.add(vectors)
        return cls(index, chunks)

    def save(self, directory: Path = INDEX_DIR):
        # On remplace l'index à chaque fois : aucun doublon après réindexation.
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "index.faiss").write_bytes(faiss.serialize_index(self.index).tobytes())
        data = {"model": EMBEDDING_MODEL, "chunks": [asdict(c) for c in self.chunks]}
        (directory / "chunks.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path = INDEX_DIR) -> "VectorStore":
        if not (directory / "index.faiss").exists():
            raise FileNotFoundError("Index introuvable. Lancez d'abord : python index.py")
        raw = np.frombuffer((directory / "index.faiss").read_bytes(), dtype="uint8")
        data = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        if data["model"] != EMBEDDING_MODEL:
            raise ValueError("Le modèle d'embeddings a changé. Relancez : python index.py")
        return cls(faiss.deserialize_index(raw), [Chunk(**c) for c in data["chunks"]])
