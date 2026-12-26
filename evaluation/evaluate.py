"""Évaluation : recherche, puis réponses avec et sans RAG sur les mêmes questions.

    python -m evaluation.evaluate --retrieval-only      # sans clé API
    python -m evaluation.evaluate                       # complet
    python -m evaluation.evaluate --compare-k           # compare plusieurs valeurs de k
"""
import argparse
import csv
import json
import time
from pathlib import Path

from src.config import TOP_K
from src.embeddings import Embedder
from src.rag_pipeline import RAGPipeline, reference
from src.retriever import Retriever
from src.vector_store import VectorStore

HERE = Path(__file__).resolve().parent


def is_hit(item, results) -> bool:
    """Le bon document ET une bonne page figurent parmi les passages retrouvés."""
    return any(r.chunk.source == item["source_attendue"]
               and any(r.chunk.page_start <= p <= r.chunk.page_end for p in item["pages_attendues"])
               for r in results)


def recall(retriever, questions, k, hybrid=True) -> float:
    answerable = [q for q in questions if q["source_attendue"]]
    return sum(is_hit(q, retriever.search(q["question"], k=k, hybrid=hybrid))
               for q in answerable) / len(answerable)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--compare-k", action="store_true")
    parser.add_argument("--sleep", type=float, default=15,
                        help="pause entre deux questions (limites de l'offre gratuite)")
    args = parser.parse_args()

    questions = json.loads((HERE / "test_questions.json").read_text(encoding="utf-8"))
    retriever = Retriever(VectorStore.load(), Embedder())

    if args.compare_k:
        print("k | vecteurs seuls | hybride")
        for k in (1, 3, 5, 8):
            print(f"{k} | {recall(retriever, questions, k, False):.0%} "
                  f"| {recall(retriever, questions, k):.0%}")
        return

    
    if args.retrieval_only:

        evaluation_results = []

        for q in questions:
            results = retriever.search(q["question"])

            best = max(
                (r.similarity for r in results),
                default=0.0
            )

            hit = is_hit(q, results) if q["source_attendue"] else False

            status = (
                "OK" if hit else "RATÉ"
            ) if q["source_attendue"] else "HORS"

            evaluation_results.append({
                "id": q["id"],
                "status": status,
                "best": best,
                "answerable": bool(q["source_attendue"]),
                "hit": hit,
            })

            print(
                f"{q['id']} {status:4} "
                f"meilleur score {best:.3f}  {q['question']}"
            )

        print(f"\nRappel@{TOP_K} : {recall(retriever, questions, TOP_K):.0%}")

        print("\n--- Simulation des seuils MIN_SCORE ---")

        for threshold in (0.75, 0.85, 0.868, 0.87, 0.89):

            false_rejections = 0#le chatbot refuse une question alors que son info existe dans le corpus
            false_acceptances = 0#le chatbot accepte une question dont l'info n'existe pas dans le corpus

            for item in evaluation_results:

                accepted = item["best"] >= threshold

                if item["answerable"] and not accepted:
                    false_rejections += 1

                if not item["answerable"] and accepted:
                    false_acceptances += 1

            print(
                f"Seuil {threshold:.3f} | "
                f"faux rejets : {false_rejections} | "
                f"fausses acceptations : {false_acceptances}"
            )

        return

    from src.generator import GroqLLM

    llm = GroqLLM()
    pipeline = RAGPipeline(retriever, llm)
    rows = []
    for q in questions:
        print(q["id"], q["question"])
        answer = pipeline.ask(q["question"])
        without_rag = llm.generate(q["question"])
        expected = q["source_attendue"]
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "reponse_attendue": q["reponse_attendue"],
            "source_attendue": f"{expected}, p. {', '.join(map(str, q['pages_attendues']))}" if expected else "aucune",
            "passage_attendu_retrouve": ("oui" if is_hit(q, answer.passages) else "non") if expected else "-",
            "reponse_rag": answer.text,
            "sources_citees": " | ".join(reference(answer.passages[n - 1].chunk) for n in answer.cited),
            "abstention_correcte": "-" if expected else ("oui" if not answer.found else "non"),
            "reponse_sans_rag": without_rag,
            "note_rag (0/1/2)": "",
            "note_sans_rag (0/1/2)": "",
            "commentaire": "",
        })
        time.sleep(args.sleep)

    output = HERE / "resultats.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nRésultats : {output}\nRemplissez à la main les notes et les commentaires.")


if __name__ == "__main__":
    main()
