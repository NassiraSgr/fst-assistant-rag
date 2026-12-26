import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
import pymupdf

from .config import DOCUMENT_TITLES


@dataclass
class Page:
    source: str          # nom du fichier
    title: str           # titre lisible du document retourne de config.py (DOCUMENT_TITLES)
    page: int            # numero de page (commence par1)
    text: str
    section: str = ""    # renseigné pour les blocs déjà structurés (tableaux)


PAGE_NUMBER = re.compile(r"^(page\s+)?\d+(\s*(/|sur)\s*\d+)?$", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Retire les numéros de page, les lignes de sommaire et les espaces parasites."""
    text = unicodedata.normalize("NFKC", text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[\ue000-\uf8ff]", "", line) # puces issues de polices speciales
        line = re.sub(r"\s+", " ", line).strip()
        if not line or PAGE_NUMBER.match(line) or re.search(r"\.{5,}\s*\d+$", line):
            continue                                      # numero de page ou sommaire
        line = re.sub(r"\.{4,}", "...", line) # champs à remplir des conventions
        lines.append(line)
    return "\n".join(lines)


def cell_text(cell) -> str:
    """Texte d'une cellule sur une seule ligne."""
    return " ".join((cell or "").split())


def compact(text: str) -> str:
    return "".join(text.split()).lower()


def table_blocks(path: Path, title: str) -> list[Page]:
    blocks = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            for table in page.find_tables():
                rows = [[cell_text(c) for c in row] for row in table.extract(x_tolerance=1)]
                if not rows or compact(rows[0][0]) != "tronccommun":
                    continue
                # Chaque semestre se termine par la ligne « power skills ». Le libelle
                # « semestre n », centre verticalement, peut etre sur n'importe quelle ligne.
                groups, group = [], []
                for row in rows[1:]:
                    group.append(row)
                    if any(compact(c) == "powerskills" for c in row[1:]):
                        groups.append(group)
                        group = []
                labels = [" ".join(r[0] for r in g if r[0]) for g in groups]
                expected = [f"Semestre {i}" for i in range(1, len(groups) + 1)]
                if group or not groups or labels != expected:
                    raise ValueError(f"{path.name} p.{number} : tableau mal lu (semestres : {labels})")
                for semester, group in zip(labels, groups):
                    for column, programme in enumerate(rows[0][1:], start=1):
                        modules = [r[column] for r in group if r[column]]
                        section = f"Tronc commun {programme}, {semester}"
                        text = f"Modules du {section} (Licence en Sciences et Techniques) :\n"
                        text += "\n".join(f"- {m}" for m in modules)
                        blocks.append(Page(path.name, title, number, text, section))
    return blocks

# retirer les entetes et les pieds de pages repetes
def remove_repeated_lines(pages: list[Page]) -> list[Page]:
    if len(pages) < 4:
        return pages
    counts = Counter(line for page in pages for line in set(page.text.split("\n")))
    repeated = {line for line, n in counts.items()
                if n > 0.7 * len(pages) and len(line) > 25}
    for page in pages:
        page.text = "\n".join(l for l in page.text.split("\n") if l not in repeated)
    return pages


def load_pdf(path: Path) -> list[Page]:
    title = DOCUMENT_TITLES.get(path.name, path.stem)
    # Les tableaux des troncs communs sont traites a part, jamais comme du texte brut.
    if path.name.startswith("Contenu-TC"):
        blocks = table_blocks(path, title)
        if not blocks:
            raise ValueError(f"{path.name} : aucun tableau « Tronc commun » détecté")
        return blocks
    pages = []
    with pymupdf.open(path) as pdf:
        for number, page in enumerate(pdf, start=1):
            text = clean_text(page.get_text("text", sort=True))
            if len(text) < 30:
                print(f"  ! {path.name} p.{number} : presque aucun texte (page scannée ?)")
                continue
            pages.append(Page(path.name, title, number, text))
    return remove_repeated_lines(pages)


def load_corpus(directory: Path) -> list[Page]:
    pages = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() == ".pdf":
            loaded = load_pdf(path)
        elif path.suffix.lower() == ".txt":
            text = clean_text(path.read_text(encoding="utf-8-sig"))
            loaded = [Page(path.name, DOCUMENT_TITLES.get(path.name, path.stem), 1, text)]
        else:
            continue
        print(f"  {path.name} : {len(loaded)} bloc(s)")
        pages.extend(loaded)
    return pages
