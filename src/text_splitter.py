import re
from dataclasses import dataclass

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .document_loader import Page

# « Article 3 : Fraudes », « Article1: Assiduité »
ARTICLE = re.compile(r"^Article\s*(\d+)\s*\.?\s*:?\s*(.*)$", re.IGNORECASE)
# Titres du guide étudiant (« 5.4. Les stages ») et des fiches filières.
GUIDE_HEADING = re.compile(r"^\d{1,2}\.(\d{1,2}\.?)?\s+[A-ZÀ-Ü].{3,80}$")
FICHE_HEADING = re.compile(r"^(Objectifs de la formation|Compétences à acquérir|Débouchés|"
                           r"Conditions d'a(ccès|dmission).*|Contenu de la formation.*|"
                           r"Semestre \d.*|Modules communs.*|Stages et projet.*|"
                           r"Coordonnateur de la filière)$")
# Normes du CNPN : « Validation d'année RG 8 »
NORM = re.compile(r"^(.*?)\s*\b(CL|FL|MD|RG)\s?(\d{1,2})$")


@dataclass
class Chunk:
    source: str
    title: str
    section: str
    page_start: int
    page_end: int
    text: str

    def embedding_text(self) -> str:
        """Texte indexé : le contexte (document, section) + le contenu."""
        return f"{self.title}\n{self.section}\n{self.text}"


def detect_section(line: str, source: str) -> str | None:
    if source.startswith("fiche_filiere"):
        return line if FICHE_HEADING.match(line) else None
    if source.startswith("Guide"):
        return line if GUIDE_HEADING.match(line) else None
    if match := ARTICLE.match(line):
        number, name = match.groups()
        name = name.strip(" :")
        if len(name) > 70:      # c'est le début du texte, pas un titre
            name = ""
        return f"Article {number}" + (f" : {name}" if name else "")
    match = NORM.match(line)
    # Une vraie ligne de titre est courte et ne se termine pas comme une phrase.
    if match and len(line) < 90 and not match[1].endswith(("norme", ".", ",")):
        return f"{match[2]} {match[3]} : {match[1]}".rstrip(" :")
    return None


def group_sections(pages: list[Page]):
    """Regroupe les lignes par (document, section), même à cheval sur deux pages."""
    sections = []
    source, name = None, ""
    for page in pages:
        if page.source != source:
            source, name = page.source, "Préambule"
            sections.append((page, name, []))
        if page.section:                      # bloc tableau : déjà complet
            sections.append((page, page.section, [(page.page, l) for l in page.text.split("\n")]))
            continue
        for line in page.text.split("\n"):
            if found := detect_section(line, page.source):
                name = found
                sections.append((page, name, []))
            sections[-1][2].append((page.page, line))
    return [s for s in sections if s[2]]


def split_long_line(page: int, line: str, size: int):
    """Coupe entre deux mots une ligne plus longue qu'un passage."""
    while len(line) > size:
        cut = line.rfind(" ", 0, size)
        cut = cut if cut > 0 else size
        yield page, line[:cut]
        line = line[cut:].strip()
    yield page, line


def split_documents(pages: list[Page], size: int = CHUNK_SIZE,
                    overlap: int = CHUNK_OVERLAP) -> list[Chunk]:
    chunks = []
    for first_page, section, lines in group_sections(pages):
        lines = [part for p, l in lines for part in split_long_line(p, l, size)]
        current, length, new_lines = [], 0, 0

        def flush():
            chunks.append(Chunk(first_page.source, first_page.title, section,
                                current[0][0], current[-1][0],
                                "\n".join(l for _, l in current)))

        for page, line in lines:
            if new_lines and length + len(line) > size:
                flush()
                # Chevauchement : on reprend les dernières lignes du passage précédent.
                kept, kept_length = [], 0
                for item in reversed(current):
                    if kept_length + len(item[1]) > overlap:
                        break
                    kept.insert(0, item)
                    kept_length += len(item[1]) + 1
                current, length, new_lines = kept, kept_length, 0
            current.append((page, line))
            length += len(line) + 1
            new_lines += 1
        if new_lines:
            flush()
    return chunks
