
import re
import unicodedata
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .config import TOP_K
from .text_splitter import Chunk


STOPWORDS = set(
    "a au aux ce ces comment dans de des du elle en est et il la le les leur "
    "ou par pas pour qu que quel quelle quelles quels qui se son sont sur un une "
    "y d l s n c".split()
)

# Filières du cycle ingénieur : sigle ou nom complet.
FILIERES = {
    "ILIA": r"ilia|ingenierie logicielle",
    "IFA": r"ifa|ingenierie de la finance|actuariat",
    "SEIT": r"seit|systemes embarques intelligents|telecommunications",
    "GCP": r"gcp|genie chimique|procedes",
    "GI": r"gi|genie informatique",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def filiere_of(chunk) -> str | None:
    """Identifie la filière d'un document spécifique."""
    source = normalize(str(chunk.source)).replace("\\", "/")
    specific = (
        "fiche_filiere",
        "reglement-int",
        "reglement-interieur",
        "reglement-interieure",
        "convention",
    )

    if not any(prefix in source for prefix in specific):
        return None

    for name in FILIERES:
        if re.search(
            rf"(?<![a-z0-9]){name.lower()}(?![a-z0-9])",
            source
        ):
            return name

    return None


def filieres_in(question: str) -> set[str]:
    text = normalize(question)

    # Génie Informatique peut aussi désigner le tronc commun.
    if "tronc commun" in text:
        return set()

    return {
        name
        for name, pattern in FILIERES.items()
        if re.search(rf"(?<!\w)(?:{pattern})(?!\w)", text)
    }


def tokenize(text: str) -> list[str]:
    return [
        word
        for word in re.findall(r"\w+", normalize(text))
        if word not in STOPWORDS
    ]


def is_curriculum_question(question: str) -> bool:
    """Détecte les questions portant sur les programmes et les modules."""
    text = normalize(question)

    keywords = (
        "module",
        "modules",
        "matiere",
        "matieres",
        "programme",
        "contenu de la formation",
        "maquette pedagogique",
        "semestre",
        "semestres",
        "enseignements",
        "cours etudies",
    )

    return any(keyword in text for keyword in keywords)


@dataclass
class Result:
    chunk: Chunk
    similarity: float


class Retriever:

    def __init__(self, store, embedder):
        self.store = store
        self.embedder = embedder
        self.bm25 = BM25Okapi(
            [tokenize(c.embedding_text()) for c in store.chunks]
        )

    def search(
        self,
        question: str,
        k: int = TOP_K,
        sources: list[str] | None = None,
        hybrid: bool = True,
    ) -> list[Result]:

        chunks = self.store.chunks

        if not chunks:
            return []

        allowed = [
            i for i, chunk in enumerate(chunks)
            if not sources or chunk.source in sources
        ]

        wanted = filieres_in(question)

        # Si une filière est mentionnée, exclure les documents
        # propres aux autres filières.
        if wanted:
            allowed = [
                i for i in allowed
                if filiere_of(chunks[i]) in wanted | {None}
            ]

        if not allowed:
            return []

        curriculum = is_curriculum_question(question)

        # Pour une question sur les modules, on récupère plus de passages
        # afin de couvrir plusieurs semestres.
        effective_k = min(
            len(allowed),
            max(k, 14) if curriculum else k
        )

        query = self.embedder.embed_query(question)

        scores, ids = self.store.index.search(
            query,
            len(chunks)
        )

        similarity = {
            int(i): float(score)
            for i, score in zip(ids[0], scores[0])
            if int(i) >= 0
        }

        # Classement vectoriel.
        rankings = [
            sorted(
                allowed,
                key=lambda i: similarity.get(i, 0.0),
                reverse=True,
            )
        ]

        if hybrid:
            # Pour les questions de programme, enrichir la recherche
            # BM25 avec le vocabulaire pédagogique.
            bm25_query = question

            if curriculum:
                bm25_query += (
                    " modules matières programme contenu formation "
                    "semestre semestres enseignements options "
                    "maquette pédagogique"
                )

            keyword_scores = self.bm25.get_scores(
                tokenize(bm25_query)
            )

            rankings.append(
                sorted(
                    (i for i in allowed if keyword_scores[i] > 0),
                    key=lambda i: keyword_scores[i],
                    reverse=True,
                )
            )

        # Reciprocal Rank Fusion.
        fused = {}

        for ranking in rankings:
            for rank, i in enumerate(ranking[:50]):
                fused[i] = fused.get(i, 0.0) + 1 / (60 + rank)

        # Pour une question sur les modules, privilégier la fiche
        # descriptive de la filière demandée.
        if curriculum and wanted:
            for i in allowed:
                source = normalize(str(chunks[i].source))

                for filiere in wanted:
                    fiche_name = f"fiche_filiere_{filiere.lower()}"

                    if fiche_name in source:
                        fused[i] = fused.get(i, 0.0) * 1.5

        best = sorted(
            fused,
            key=lambda i: fused[i],
            reverse=True,
        )[:effective_k]

        return [
            Result(chunks[i], similarity.get(i, 0.0))
            for i in best
        ]
