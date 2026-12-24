"""Paramètres du projet (un seul endroit à modifier)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CORPUS_DIR = ROOT / "data" / "corpus"
INDEX_DIR = ROOT / "data" / "index"

# Modèle multilingue (français, arabe...), 384 dimensions, jusqu'à 512 tokens.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
CHUNK_SIZE = 900      # caractères : un article ou une norme tient souvent en entier
CHUNK_OVERLAP = 150   # évite de perdre une règle coupée entre deux passages

TOP_K = 5
# Sous ce score cosinus, on s'abstient sans appeler le LLM.
# À calibrer avec : python -m evaluation.evaluate --retrieval-only
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.75"))

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

NOT_FOUND = "Information non trouvée dans les documents."

# Titres lisibles : ils sont ajoutés à chaque passage, ce qui permet de
# distinguer des documents presque identiques (règlements et fiches des filières).
# Un nouveau fichier sans titre ici garde son nom de fichier.
DOCUMENT_TITLES = {
    "cireg.pdf": "Cahier des normes pédagogiques nationales du Cycle Ingénieur (CNPN 2014)",
    "RG5.pdf": "Règlement d'évaluation de la Licence en Sciences et Techniques (LST, FST, RG5 2025)",
    "Reglement-interieure-ILIA-26-27.pdf": "Règlement intérieur du cycle ingénieur ILIA (Ingénierie Logicielle et Intelligence Artificielle) 2026-2027",
    "Reglement-Interieur-IFA-1.pdf": "Règlement intérieur du cycle ingénieur IFA (Ingénierie de la Finance et de l'Actuariat) 2026-2027",
    "Reglement-Interieur-du-Cycle-dIngenieur-SEIT-2026-2027-1.pdf": "Règlement intérieur du cycle ingénieur SEIT (Systèmes Embarqués Intelligents et Télécommunications) 2026-2027",
    "REGLEMENT-INTERIEUR_Cycle-ingenieur-GCP-2026.pdf": "Règlement intérieur du cycle ingénieur GCP (Génie Chimique et Procédés)",
    "Reglement-Interieur-GI.pdf": "Règlement intérieur du cycle ingénieur GI (Génie Informatique)",
    "fiche_filiere_gcp.txt": "Fiche de la filière GCP (Génie Chimique et Procédés), cycle ingénieur",
    "fiche_filiere_gi.txt": "Fiche de la filière GI (Génie Informatique), cycle ingénieur",
    "fiche_filiere_ifa.txt": "Fiche de la filière IFA (Ingénierie de la Finance et de l'Actuariat), cycle ingénieur",
    "fiche_filiere_ilia.txt": "Fiche de la filière ILIA (Ingénierie Logicielle et Intelligence Artificielle), cycle ingénieur",
    "fiche_filiere_seit.txt": "Fiche de la filière SEIT (Systèmes Embarqués Intelligents et Télécommunications), cycle ingénieur",
    "Contenu-TC-MIPC.pdf": "Troncs communs LST : mécanique, physique, mathématiques, informatique, électrique, chimie",
    "Contenu-TC-BG.pdf": "Troncs communs LST : Génie Biologique / Environnement et Géosciences",
    "Guide_etudiant_FSTE_2026_2027.pdf": "Guide pratique de l'étudiant de la FSTE 2026-2027",
    "Convention de stage-ILIA-observation&pfa.pdf": "Convention de stage d'observation et PFA, filière ILIA",
    "Convention-de-stage-ci-ifa_observation&pfa.pdf": "Convention de stage d'observation et PFA, filière IFA",
    "Convention_stage_PFE.pdf": "Convention de stage PFE (projet de fin d'études), FST Errachidia",
}
