"""Indexation du corpus : extraction -> découpage -> embeddings -> index FAISS.

Usage : python index.py
"""
from src.config import CORPUS_DIR, INDEX_DIR
from src.document_loader import load_corpus
from src.embeddings import Embedder
from src.text_splitter import split_documents
from src.vector_store import VectorStore


def main():
    print("1. Extraction et nettoyage")
    pages = load_corpus(CORPUS_DIR)
    if not pages:
        raise SystemExit(f"Aucun texte trouvé dans {CORPUS_DIR}")

    chunks = split_documents(pages)
    print(f"2. Découpage : {len(chunks)} passages")

    print("3. Calcul des embeddings")
    vectors = Embedder().embed_passages([c.embedding_text() for c in chunks])

    VectorStore.build(chunks, vectors).save()
    print(f"4. Index enregistré dans {INDEX_DIR} (dimension {vectors.shape[1]})")


if __name__ == "__main__":
    main()
