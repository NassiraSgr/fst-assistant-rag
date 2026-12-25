"""Interface Streamlit de FST Assistant, aux couleurs de l'UMI et de la FSTE.

Fichier autonome : le logo est lu dans le guide étudiant du corpus.
"""
import base64
import csv
import html
import io
import logging
import time
from datetime import datetime
from pathlib import Path

import pymupdf
import streamlit as st
from PIL import Image
from streamlit import config as st_config

from src.config import CORPUS_DIR, DOCUMENT_TITLES, GROQ_MODEL, INDEX_DIR, TOP_K
from src.text_splitter import FICHE_HEADING

FILIERES = {
    "ILIA": "Ingénierie Logicielle et Intelligence Artificielle",
    "GI": "Génie Informatique",
    "IFA": "Ingénierie de la Finance et de l'Actuariat",
    "SEIT": "Systèmes Embarqués Intelligents et Télécommunications",
    "GCP": "Génie Chimique et Procédés",
}

# --- Apparence ---------------------------------------------------------------
# Couleurs relevées dans le logo UMI | FSTE.
THEME = {
    "theme.base": "light",
    "theme.primaryColor": "#007EA4",
    "theme.backgroundColor": "#F4F8FA",
    "theme.secondaryBackgroundColor": "#E3EFF3",
    "theme.textColor": "#22323A",
    "theme.linkColor": "#00678A",
    "theme.borderColor": "#CFDFE5",
    "theme.baseRadius": "10px",
    "theme.sidebar.backgroundColor": "#00394B",
    "theme.sidebar.secondaryBackgroundColor": "#0A5167",
    "theme.sidebar.textColor": "#FFFFFF",
    "theme.sidebar.borderColor": "#1B6078",
}

CSS = """
/* Charte UMI | FSTE : bleu et orange du logo */
:root {
  --bleu: #007EA4;
  --bleu-nuit: #00394B;
  --bleu-clair: #E3EFF3;
  --orange: #F7941D;
  --encre: #22323A;
  --gris: #51636C;
  --trait: #CFDFE5;
}

.block-container { max-width: 960px; padding-top: 3.5rem; padding-bottom: 3rem; }

/* Menu : logo sur fond blanc, page active marquée en orange */
[data-testid="stSidebarHeader"] {
  background: #fff; height: auto; padding: 18px 16px; margin-bottom: 14px; border-radius: 0 0 12px 12px;
}
[data-testid="stSidebarHeader"] img { height: auto; width: 100%; max-width: 205px; max-height: none; }
[data-testid="stSidebarHeader"] button, [data-testid="stSidebarHeader"] button * { color: var(--encre) !important; }
[data-testid="stSidebarNavLink"] { padding: 9px 12px; margin: 2px 0; border-left: 4px solid transparent; }
[data-testid="stSidebarNavLink"][aria-current="page"] { background: #0A5167; border-left-color: var(--orange); }

/* Bandeau d'accueil */
.bandeau {
  background: var(--bleu); border-bottom: 6px solid var(--orange); border-radius: 16px;
  padding: 30px 24px 26px; text-align: center; margin-bottom: 18px;
}
.bandeau .logo { display: inline-block; background: #fff; border-radius: 12px; padding: 16px 24px; margin-bottom: 18px; }
.bandeau .logo img { display: block; width: 330px; max-width: 100%; }
.bandeau h1 { color: #fff; font-size: 1.9rem; line-height: 1.2; padding: 0; margin: 0 0 6px; }
.bandeau p { color: #fff; margin: 0; }

.message {
  background: #fff; border: 1px solid var(--trait); border-left: 5px solid var(--orange);
  border-radius: 10px; padding: 16px 20px; margin-bottom: 6px; line-height: 1.6;
}

/* Raccourcis de l'accueil */
[class*="st-key-theme_"] button {
  min-height: 118px; background: #fff; justify-content: flex-start; align-items: flex-start;
  text-align: left; padding: 16px;
}
[class*="st-key-theme_"] button p { text-align: left; font-size: .88rem; line-height: 1.45; white-space: normal; }
[class*="st-key-theme_"] button strong { display: block; color: var(--bleu); font-size: 1.02rem; }
[class*="st-key-theme_"] button:hover { border-color: var(--bleu); background: var(--bleu-clair); }

/* Conversation */
[class*="st-key-reponse_"] { background: #fff; }
.etat { border-radius: 8px; padding: 8px 14px; font-weight: 600; }
.etat.ok { background: var(--bleu); color: #fff; }
.etat.vide { background: #FDEBD3; color: #6B3A00; }
.temps { color: var(--gris); font-size: .85rem; }
.source { border-left: 4px solid var(--orange); padding: 4px 12px; margin: 6px 0; }
.source b { color: var(--bleu); }

.pied { color: var(--gris); font-size: .82rem; text-align: center; margin-top: 2.5rem; }

@media (max-width: 640px) {
  .bandeau { padding: 20px 14px; }
  .bandeau h1 { font-size: 1.45rem; }
  .bandeau .logo { padding: 12px 14px; }
  [class*="st-key-theme_"] button { min-height: 0; }
}
"""


@st.cache_data
def charger_logo():
    """Extrait le logo UMI | FSTE de la couverture du guide étudiant."""
    guide = next(CORPUS_DIR.rglob("Guide_etudiant*.pdf"), None)
    if guide is None:
        return None, None
    with pymupdf.open(guide) as pdf:
        xref, masque, *_ = pdf[0].get_images(full=True)[0]
        logo = Image.open(io.BytesIO(pdf.extract_image(xref)["image"])).convert("RGB")
        alpha = Image.open(io.BytesIO(pdf.extract_image(masque)["image"])).convert("L")
    logo.putalpha(alpha.resize(logo.size))
    icone = Image.new("RGBA", (120, 120), "white")      # emblème de la FSTE seul
    embleme = logo.crop((374, 0, 490, 104))
    icone.paste(embleme, (2, 8), embleme)
    return logo, icone


LOGO, ICONE = charger_logo()
st.set_page_config(page_title="FST Assistant", page_icon=ICONE or "🎓", layout="wide")
if st_config.get_option("theme.primaryColor") != THEME["theme.primaryColor"]:
    for option, valeur in THEME.items():
        st_config.set_option(option, valeur)
    st.rerun()                          # applique le thème dès le premier affichage
st.html(f"<style>{CSS}</style>")

# --- État de la session (propre à chaque visiteur) ---------------------------
state = st.session_state
state.setdefault("echanges", [])        # toutes les questions posées
state.setdefault("conversation", 1)     # numéro de la conversation affichée
state.setdefault("question", None)      # question en attente de réponse
state.setdefault("sources", [])         # filtre de documents
state.setdefault("k", TOP_K)
state.setdefault("voir_temps", True)


# --- Moteur RAG --------------------------------------------------------------
@st.cache_resource(show_spinner="Préparation de l'assistant. La première fois, l'index est créé : "
                                "cela peut prendre plusieurs minutes…")
def load_pipeline():
    from src.embeddings import Embedder
    from src.generator import GroqLLM
    from src.rag_pipeline import RAGPipeline
    from src.retriever import Retriever
    from src.vector_store import VectorStore

    llm = GroqLLM()                     # vérifie la clé avant le long travail d'indexation
    if not (INDEX_DIR / "index.faiss").exists():
        import index
        try:
            index.main()
        except SystemExit as error:     # corpus vide
            raise RuntimeError(str(error)) from error
    return RAGPipeline(Retriever(VectorStore.load(), Embedder()), llm)


@st.cache_data
def lister_documents() -> dict[str, str]:
    """{chemin: titre} des documents du corpus."""
    return {str(p): DOCUMENT_TITLES.get(p.name, p.stem)
            for p in sorted(CORPUS_DIR.rglob("*")) if p.suffix.lower() in (".pdf", ".txt")}


@st.cache_data
def logo_html() -> str:
    if LOGO is None:
        return ""
    tampon = io.BytesIO()
    LOGO.save(tampon, format="PNG")
    image = base64.b64encode(tampon.getvalue()).decode()
    return (f'<div class="logo"><img src="data:image/png;base64,{image}" '
            'alt="Université Moulay Ismaïl, Faculté des Sciences et Techniques"></div>')


def lire_fiche(sigle: str) -> dict[str, str]:
    """Renvoie {titre de rubrique: contenu} pour la fiche d'une filière."""
    chemin = next(CORPUS_DIR.rglob(f"fiche_filiere_{sigle.lower()}.txt"), None)
    if chemin is None:
        return {}
    rubriques, titre = {}, None
    for ligne in chemin.read_text(encoding="utf-8-sig").splitlines():
        ligne = ligne.strip()
        if FICHE_HEADING.match(ligne):
            titre = ligne
            rubriques[titre] = []
        elif titre:
            rubriques[titre].append(ligne)
    return {t: "\n".join(lignes).strip() for t, lignes in rubriques.items() if any(lignes)}


# --- Éléments communs --------------------------------------------------------
def demander(question: str, sources: list[str] | None = None):
    """Envoie une question à la page Assistant."""
    state.question = question
    if sources is not None:
        state.sources = sources
    st.switch_page(PAGE_ASSISTANT)


def pied_de_page():
    st.html("<div class='pied'>Projet étudiant de la FST Errachidia. "
            "Vérifiez les informations importantes auprès de la scolarité.</div>")


def afficher_erreur(titre: str, error: Exception):
    logging.error(titre, exc_info=error)
    message = str(error)
    if "GROQ_API_KEY" in message:
        st.error("La clé Groq est absente. Ajoutez `GROQ_API_KEY=...` dans le fichier `.env`, "
                 "puis relancez l'application.")
    else:
        st.error(titre)
    with st.expander("Détails techniques"):
        st.code(f"{type(error).__name__}: {message}")


def basculer(echange: dict, champ: str, valeur):
    echange[champ] = None if echange[champ] == valeur else valeur


def afficher_reponse(echange: dict, prefixe: str = ""):
    from src.rag_pipeline import reference

    answer, cle = echange["answer"], f"{prefixe}{echange['id']}"
    with st.container(border=True, key=f"reponse_{cle}"):
        if answer.found:
            st.html("<div class='etat ok'>Réponse</div>")
        else:
            st.html("<div class='etat vide'>Aucune réponse dans les documents</div>")
        st.markdown(answer.text)
        if answer.note:
            st.caption(answer.note)

        if answer.cited:
            with st.expander(f"Sources utilisées ({len(answer.cited)})", icon=":material/menu_book:"):
                for numero in answer.cited:
                    chunk = answer.passages[numero - 1].chunk
                    st.html(f"<div class='source'><b>[{numero}]</b> {html.escape(chunk.title)}<br>"
                            f"<span class='temps'>{html.escape(reference(chunk))}</span></div>")
        if answer.passages:
            with st.expander(f"Passages retrouvés ({len(answer.passages)})", icon=":material/search:"):
                for numero, resultat in enumerate(answer.passages, start=1):
                    st.markdown(f"**[{numero}] {resultat.chunk.title}**")
                    st.caption(f"{reference(resultat.chunk)} · similarité {resultat.similarity:.3f}")
                    st.text(resultat.chunk.text)

        if state.voir_temps:
            st.html(f"<div class='temps'>Temps de réponse : {echange['duree']:.2f} s</div>")

        with st.container(horizontal=True):
            for champ, valeur, libelle, icone in (
                ("avis", "utile", "Utile", "thumb_up"),
                ("avis", "pas utile", "Pas utile", "thumb_down"),
                ("favori", True, "Favori", "star"),
            ):
                st.button(libelle, icon=f":material/{icone}:", key=f"{valeur}_{cle}",
                          type="primary" if echange[champ] == valeur else "secondary",
                          on_click=basculer, args=(echange, champ, valeur))


# --- Pages -------------------------------------------------------------------
def page_accueil():
    st.html(f"""<div class="bandeau">
{logo_html()}
<h1>FST Assistant</h1>
<p>Assistant documentaire de la FST Errachidia</p></div>
<div class="message"><b>Bonjour ! Quelle est votre question ?</b><br>
Je réponds à partir de {len(lister_documents())} documents de la faculté : formations,
règlements, stages et guide de l'étudiant. Chaque réponse indique ses sources.</div>""")

    with st.container():
        if question := st.chat_input("Posez votre question…", key="saisie_accueil"):
            demander(question)

    st.markdown("#### Que souhaitez-vous savoir ?")
    themes = [
        ("school", "Formations", "Modules par semestre", "Quels sont les modules de la filière ILIA ?"),
        ("gavel", "Règlements", "Validation et absences", "Comment valider une année en LST ?"),
        ("work", "Stages", "Conventions, PFA et PFE", "Que prévoit la convention de stage PFE ?"),
        ("login", "Admission", "Accès au cycle ingénieur", "Quelles sont les conditions d'accès au cycle ingénieur ILIA ?"),
    ]
    for i, (colonne, (icone, titre, detail, question)) in enumerate(zip(st.columns(4), themes)):
        if colonne.button(f"**{titre}**\n\n{detail}", icon=f":material/{icone}:",
                          key=f"theme_{i}", help=question, width="stretch"):
            demander(question)
    pied_de_page()


def page_assistant():
    gauche, droite = st.columns([3, 1], vertical_alignment="center")
    gauche.markdown("### Assistant")
    if droite.button("Nouvelle conversation", icon=":material/add:", width="stretch"):
        state.conversation += 1
        state.question = None
        st.rerun()

    if state.sources:
        titres = ", ".join(DOCUMENT_TITLES.get(s, s) for s in state.sources)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption(f"Recherche limitée à : {titres}")
            if st.button("Chercher partout", icon=":material/close:"):
                state.sources = []
                st.rerun()

    try:
        pipeline = load_pipeline()
    except Exception as error:
        afficher_erreur("L'assistant n'a pas pu démarrer.", error)
        return

    courants = [e for e in state.echanges if e["conversation"] == state.conversation]
    saisie = st.chat_input("Posez votre question…", key="saisie_assistant")
    question = saisie or state.question
    state.question = None

    if not courants and not question:
        st.info("Posez une question ci-dessous, par exemple : « Quels sont les modules de la filière GI ? »")

    for echange in courants:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(echange["question"])
        with st.chat_message("assistant", avatar=ICONE or ":material/school:"):
            afficher_reponse(echange)

    if question:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(question)
        with st.chat_message("assistant", avatar=ICONE or ":material/school:"):
            try:
                with st.spinner("Recherche dans les documents de la faculté…"):
                    debut = time.perf_counter()
                    answer = pipeline.ask(question, k=state.k, sources=state.sources)
                    duree = time.perf_counter() - debut
            except Exception as error:
                afficher_erreur("La réponse n'a pas pu être générée. Vérifiez la connexion et la clé "
                                "Groq, puis réessayez.", error)
                return
        state.echanges.append({
            "id": len(state.echanges) + 1, "conversation": state.conversation,
            "date": datetime.now(), "question": question, "answer": answer, "duree": duree,
            "avis": None, "favori": None,
        })
        st.rerun()


def page_documentation():
    st.markdown("### Documentation")
    recherche = st.text_input("Rechercher un document", placeholder="Ex. : règlement, stage, ILIA").lower()
    documents = {c: t for c, t in lister_documents().items() if recherche in f"{t} {c}".lower()}
    st.caption(f"{len(documents)} document(s)")
    for chemin, titre in documents.items():
        fichier = Path(chemin)
        with st.container(border=True):
            texte, actions = st.columns([3, 2], vertical_alignment="center")
            texte.markdown(f"**{titre}**")
            texte.caption(fichier.name)
            with actions.container(horizontal=True, horizontal_alignment="right"):
                st.download_button("Télécharger", fichier.read_bytes(), file_name=fichier.name,
                                   icon=":material/download:", key=f"doc_{fichier.name}")
                if st.button("Interroger", icon=":material/chat:", key=f"ask_{fichier.name}"):
                    state.sources = [fichier.name]
                    state.conversation += 1
                    st.switch_page(PAGE_ASSISTANT)
    pied_de_page()


def page_filieres():
    st.markdown("### Filières du cycle ingénieur")
    sigle = st.segmented_control("Filière", list(FILIERES), default="ILIA",
                                 label_visibility="collapsed") or "ILIA"
    st.markdown(f"#### {sigle} : {FILIERES[sigle]}")
    fiche = lire_fiche(sigle)
    if not fiche:
        st.warning("La fiche de cette filière est absente du corpus.")
        return

    semestres = {t: c for t, c in fiche.items() if t.startswith(("Semestre", "Modules communs"))}
    for titre, contenu in fiche.items():
        if titre in semestres or titre.startswith("Contenu"):
            continue
        with st.expander(titre, expanded=titre.startswith("Objectifs")):
            st.markdown(contenu)
    if semestres:
        st.markdown("#### Programme")
        for onglet, contenu in zip(st.tabs(list(semestres)), semestres.values()):
            onglet.markdown(contenu)
    if st.button(f"Poser une question sur {sigle}", icon=":material/chat:", type="primary"):
        state.sources = [f"fiche_filiere_{sigle.lower()}.txt"]
        state.conversation += 1
        st.switch_page(PAGE_ASSISTANT)
    pied_de_page()


def page_favoris():
    st.markdown("### Favoris")
    favoris = [e for e in state.echanges if e["favori"]]
    if not favoris:
        st.info("Aucun favori. Cliquez sur « Favori » sous une réponse pour la retrouver ici.")
    for echange in reversed(favoris):
        st.markdown(f"**{echange['question']}**")
        afficher_reponse(echange, prefixe="fav_")


def exporter_csv() -> bytes:
    tampon = io.StringIO()
    sortie = csv.writer(tampon, delimiter=";")
    sortie.writerow(["date", "question", "reponse", "avis", "favori", "duree_s"])
    for e in state.echanges:
        a = e["answer"]
        sortie.writerow([f"{e['date']:%Y-%m-%d %H:%M}", e["question"], a.text, e["avis"] or "",
                         "oui" if e["favori"] else "", f"{e['duree']:.2f}"])
    return tampon.getvalue().encode("utf-8-sig")      # utf-8-sig : accents corrects dans Excel


def page_historique():
    st.markdown("### Historique")
    if not state.echanges:
        st.info("Aucune question pour le moment.")
        return
    st.caption("L'historique est effacé quand vous fermez ou rechargez la page. "
               "Exportez-le pour le garder.")
    with st.container(horizontal=True):
        st.download_button("Exporter en CSV", exporter_csv(), "historique_fst_assistant.csv",
                           "text/csv", icon=":material/download:")
        if st.button("Tout effacer", icon=":material/delete:"):
            state.echanges = []
            st.rerun()
    for echange in reversed(state.echanges):
        with st.container(border=True):
            texte, action = st.columns([4, 1], vertical_alignment="center")
            texte.markdown(f"**{echange['question']}**")
            texte.caption(f"{echange['date']:%H:%M} · conversation {echange['conversation']}"
                          + (f" · {echange['avis']}" if echange["avis"] else ""))
            if action.button("Rouvrir", key=f"rouvrir_{echange['id']}", width="stretch"):
                state.conversation = echange["conversation"]
                st.switch_page(PAGE_ASSISTANT)


def page_parametres():
    st.markdown("### Paramètres")
    # Streamlit oublie la valeur d'un widget quand on change de page : on la recopie.
    for cle in ("sources", "k", "voir_temps"):
        state.setdefault(f"w_{cle}", state[cle])
    noms = {Path(c).name: t for c, t in lister_documents().items()}
    state.sources = st.multiselect("Documents à consulter", list(noms), key="w_sources",
                                   format_func=noms.get, placeholder="Tous les documents")
    state.k = st.slider("Nombre de passages transmis au modèle", 1, 10, key="w_k",
                        help="Plus de passages : réponse plus complète, mais plus lente.")
    state.voir_temps = st.toggle("Afficher les temps de réponse", key="w_voir_temps")
    st.divider()
    st.markdown(f"**Modèle de génération** : `{GROQ_MODEL}`")
    st.caption("La recherche se fait sur cette machine. Votre question et les passages retrouvés "
               "sont envoyés à Groq pour rédiger la réponse : n'écrivez pas d'informations personnelles.")


# --- Navigation --------------------------------------------------------------
PAGE_ASSISTANT = st.Page(page_assistant, title="Assistant", icon=":material/chat:", url_path="assistant")
if LOGO is not None:
    st.logo(LOGO, size="large")
st.navigation([
    st.Page(page_accueil, title="Accueil", icon=":material/home:", default=True),
    PAGE_ASSISTANT,
    st.Page(page_documentation, title="Documentation", icon=":material/description:", url_path="documentation"),
    st.Page(page_filieres, title="Filières", icon=":material/school:", url_path="filieres"),
    st.Page(page_favoris, title="Favoris", icon=":material/star:", url_path="favoris"),
    st.Page(page_historique, title="Historique", icon=":material/history:", url_path="historique"),
    st.Page(page_parametres, title="Paramètres", icon=":material/settings:", url_path="parametres"),
]).run()