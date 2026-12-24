import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from .config import DOCUMENT_TITLES


@dataclass
class Page:
    source: str          # nom du fichier
    title: str           # titre lisible du document
    page: int            # numéro de page (commence à 1)
    text: str
    section: str = ""    # renseigne pour tableaux


PAGE_NUMBER = re.compile(r"^(page\s+)?\d+(\s*(/|sur)\s*\d+)?$", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Retire les numéros de page, les lignes de sommaire et les espaces parasites."""
    text = unicodedata.normalize("NFKC", text)
    lines = []
    for line in text.splitlines():
        line = re.sub(r"[\ue000-\uf8ff]", "", line)      # puces issues de polices spéciales
        line = re.sub(r"\s+", " ", line).strip()
        if not line or PAGE_NUMBER.match(line) or re.search(r"\.{5,}\s*\d+$", line):
            continue                                      # numéro de page ou sommaire
        line = re.sub(r"\.{4,}", "...", line)             # champs à remplir des conventions
        lines.append(line)
    return "\n".join(lines)


def table_blocks(page, source: str, title: str, number: int) -> list[Page]:
    """Transforme un tableau « semestre x filière » en un bloc par couple.

    Une extraction de texte ordinaire mélange les deux colonnes et place le mot
    « Semestre » au milieu des modules : le LLM attribuerait mal les modules.
    """
    blocks = []
    for table in page.find_tables().tables:
        rows = table.extract()
        if not rows or "Tronc commun" not in " ".join((rows[0][0] or "").split()):
            continue
        programmes = [" ".join(p.split()) for p in rows[0][1:]]
        # Le libellé « Semestre N » est centré verticalement dans une cellule fusionnée :
        # il peut apparaître après les premiers modules. Chaque semestre se termine
        # par la ligne « Power Skills », c'est elle qui délimite les blocs.
        groups, group = [], []
        for row in rows[1:]:
            group.append(row)
            if "Power Skills" in row[1:]:
                groups.append(group)
                group = []
        if group:
            groups.append(group)
        for group in groups:
            semester = next((r[0] for r in group if r[0]), "Semestre non précisé")
            for column, programme in enumerate(programmes, start=1):
                modules = [" ".join(r[column].split()) for r in group if r[column]]
                section = f"Tronc commun {programme}, {semester}"
                text = f"Modules du {section} (Licence en Sciences et Techniques) :\n"
                text += "\n".join(f"- {m}" for m in modules)
                blocks.append(Page(source, title, number, text, section))
    return blocks


def remove_repeated_lines(pages: list[Page]) -> list[Page]:
    """Retire les en-têtes et pieds de page répétés (documents d'au moins 4 pages)."""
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
    pages = []
    with pymupdf.open(path) as pdf:
        for number, page in enumerate(pdf, start=1):
            blocks = table_blocks(page, path.name, title, number)
            if blocks:
                pages.extend(blocks)
                continue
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
