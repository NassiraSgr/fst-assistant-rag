import sys

from src.embeddings import Embedder
from src.rag_pipeline import reference
from src.retriever import Retriever
from src.vector_store import VectorStore

if len(sys.argv) < 2:
    raise SystemExit('Usage : python search.py "votre question"')

retriever = Retriever(VectorStore.load(), Embedder())
for rank, r in enumerate(retriever.search(" ".join(sys.argv[1:])), start=1):
    print(f"\n[{rank}] similarité {r.similarity:.3f} | {reference(r.chunk)}")
    print(r.chunk.text[:300])
