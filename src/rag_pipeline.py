import re
from dataclasses import dataclass, field

from .config import MIN_SCORE, NOT_FOUND, TOP_K
from .generator import SYSTEM_PROMPT, build_prompt

CITATION = re.compile(r"[\[【]\s*(\d+(?:\s*[,;]\s*\d+)*)[^\]】]*[\]】]")


@dataclass
class Answer:
    text: str
    passages: list = field(default_factory=list)# tous les passages retrouves
    cited: list = field(default_factory=list) #numeros reellement cites
    note: str = ""

    @property
    def found(self) -> bool:
        return self.text != NOT_FOUND

#uniformisation des citations et la suppresssion des numeros qui correspondent a rien
def check_citations(text: str, n_passages: int) -> tuple[str, list[int]]:
    cited = set()

    def replace(match):
        numbers = [int(x) for x in re.findall(r"\d+", match[1])]
        valid = [n for n in numbers if 1 <= n <= n_passages]
        cited.update(valid)
        return "".join(f"[{n}]" for n in valid)

    return CITATION.sub(replace, text), sorted(cited)

#fonction qui montre la reference construite a partir des metadonnes et jamis ecrites ou bien inventes par llm
def reference(chunk) -> str:
    pages = f"p. {chunk.page_start}"
    if chunk.page_end != chunk.page_start:
        pages += f"-{chunk.page_end}"
    return f"{chunk.source}, {pages}, {chunk.section}"


class RAGPipeline:
    def __init__(self, retriever, llm, min_score: float = MIN_SCORE):
        self.retriever = retriever
        self.llm = llm
        self.min_score = min_score

    def ask(self, question: str, k: int = TOP_K, sources=None) -> Answer:
        results = self.retriever.search(question, k=k, sources=sources)
        if not results or max(r.similarity for r in results) < self.min_score:
            return Answer(NOT_FOUND, results, note="Aucun passage assez proche de la question.")

        raw = self.llm.generate(build_prompt(question, results), system=SYSTEM_PROMPT)
        if NOT_FOUND.rstrip(".").lower() in raw.lower() and len(raw) < 2 * len(NOT_FOUND):
            return Answer(NOT_FOUND, results)

        text, cited = check_citations(raw, len(results))
        if not cited:
            return Answer(NOT_FOUND, results,
                          note="Réponse écartée : elle ne citait aucun passage fourni.")
        return Answer(text, results, cited)
