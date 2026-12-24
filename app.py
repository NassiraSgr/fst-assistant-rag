"""Interface FST Assistant — identité botanique."""
import html
import logging
import streamlit as st

from src.config import GROQ_MODEL, TOP_K
from src.embeddings import Embedder
from src.generator import GroqLLM
from src.rag_pipeline import RAGPipeline, reference
from src.retriever import Retriever
from src.vector_store import VectorStore

st.set_page_config(
    page_title="FST Assistant | Votre espace académique",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,750&family=Instrument+Sans:wght@400;500;600;700&display=swap');
:root{--forest:#14372B;--moss:#4F7A5B;--lime:#D4EC8E;--mist:#F4F7F1;--white:#FFFFFF;--ink:#17271F;--muted:#5F7067;--line:#DCE5DA}
.stApp{background:var(--mist);color:var(--ink)}
.stApp p,.stApp li,.stApp label,.stApp button,.stApp textarea{font-family:'Instrument Sans',sans-serif}
h1,h2,h3,.display{font-family:'Bricolage Grotesque',sans-serif!important;color:var(--ink)}
[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1040px;padding-top:3rem;padding-bottom:7rem}
section[data-testid="stSidebar"]{background:var(--forest)}
section[data-testid="stSidebar"] :is(p,label,h4,.display){color:#EDF4E8!important}
section[data-testid="stSidebar"] .stButton>button{background:var(--lime);border:0}
section[data-testid="stSidebar"] .stButton>button p{color:var(--forest)!important;font-weight:700}
.brand{display:flex;align-items:center;gap:10px;font-weight:750;font-size:1.25rem}
.brand span{display:grid;place-items:center;width:36px;height:36px;border-radius:50% 50% 50% 4px;background:var(--lime);color:var(--forest)}
.hero{display:grid;grid-template-columns:1.7fr 1fr;gap:28px;align-items:center;background:var(--forest);border-radius:28px;padding:clamp(26px,4vw,48px);margin:1.2rem 0 2rem}
.hero h1{color:#fff!important;font-size:clamp(2rem,4.2vw,3.4rem);line-height:1.05;letter-spacing:-.03em;padding:0;margin:0 0 16px}
.hero p{color:#D7E5D6!important;line-height:1.65;margin:0;max-width:52ch}
/* Élément signature : une feuille qui porte les chiffres réels de l'index */
.leaf{background:var(--lime);color:var(--forest);border-radius:50% 8px 50% 8px;aspect-ratio:1;max-width:250px;width:100%;justify-self:center;display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center}
.leaf b{font-family:'Bricolage Grotesque',sans-serif;font-size:4.2rem;line-height:1}
.leaf small{font-size:.9rem;font-weight:600;line-height:1.5}
.stButton>button{border-radius:14px;border:1px solid var(--line);background:var(--white);color:var(--ink);transition:border-color .15s,background .15s}
.stButton>button:hover{border-color:var(--moss);background:#EBF3E4;color:var(--forest)}
.stButton>button:focus-visible{outline:3px solid var(--moss);outline-offset:2px}
[class*="st-key-topic_"] button{min-height:150px;width:100%;justify-content:flex-start;align-items:flex-start;padding:18px;border-radius:20px 20px 20px 6px}
[class*="st-key-topic_"] button p{text-align:left;font-size:.86rem;line-height:1.5}
[class*="st-key-topic_"] button strong{font-size:1.05rem;color:var(--forest)}
[data-testid="stChatMessage"]{background:var(--white);border:1px solid var(--line);border-radius:18px;padding:18px}
[data-testid="stChatInput"]{background:var(--white);border:1px solid #BFD0BC;border-radius:18px}
[data-testid="stExpander"]{background:var(--white);border-radius:14px}
.source{display:flex;gap:12px;align-items:center;background:var(--mist);border-left:4px solid var(--moss);border-radius:0 12px 12px 0;padding:11px 14px;margin:8px 0;font-size:.9rem}
.source b{color:var(--moss)}
.footer-note{text-align:center;color:var(--muted);font-size:.8rem;padding-top:1.5rem}
@media(max-width:700px){.hero{grid-template-columns:1fr}.leaf{max-width:170px}.leaf b{font-size:3rem}}
/* Lisibilité : couleurs imposées, même si Streamlit est en thème sombre */
:root{color-scheme:light}
[data-testid="stMain"] [data-testid="stMarkdownContainer"],
[data-testid="stMain"] [data-testid="stMarkdownContainer"] :is(p,li,strong,em,h3,h4,td,th,span),
[data-testid="stMain"] :is([data-testid="stText"],[data-testid="stExpander"] summary),
[data-testid="stMain"] [data-testid="stText"] *{color:var(--ink)!important}
[data-testid="stMain"] [data-testid="stCaptionContainer"] *{color:var(--muted)!important}
[data-testid="stMain"] .hero h1{color:#fff!important}
[data-testid="stMain"] .hero p{color:#D7E5D6!important}
[data-testid="stMain"] .source b{color:var(--moss)!important}
[data-testid="stMain"] .stButton>button,[data-testid="stExpander"] details{background:var(--white)}
[data-testid="stBottom"],[data-testid="stBottom"]>div{background:var(--mist)!important}
[data-testid="stChatInput"] :is(div,textarea){background:var(--white)!important;color:var(--ink)!important}
[data-testid="stChatInput"] textarea{-webkit-text-fill-color:var(--ink)}
[data-testid="stChatInput"] textarea::placeholder{color:var(--muted)!important;-webkit-text-fill-color:var(--muted)}
/* Texte noir partout sur fond clair, sans gris ni transparence */
:root{--ink:#06110B;--muted:#06110B}
html body .stApp [data-testid="stChatMessage"],
html body .stApp [data-testid="stChatMessage"] *,
html body .stApp [data-testid="stExpander"] *,
html body .stApp .block-container :is(h3,h3 *,.footer-note){
  color:#06110B!important;-webkit-text-fill-color:#06110B!important;opacity:1!important}
html body .stApp section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
html body .stApp section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] *{
  color:#FFFFFF!important;opacity:1!important}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Préparation de votre espace académique...")
def load_pipeline() -> RAGPipeline:
    return RAGPipeline(Retriever(VectorStore.load(), Embedder()), GroqLLM())


def show_answer(answer):
    st.markdown(answer.text)
    if answer.note:
        st.caption(answer.note)
    if answer.cited:
        st.markdown("**Références utilisées**")
        for number in answer.cited:
            label = html.escape(str(reference(answer.passages[number-1].chunk)))
            st.markdown(f"<div class='source'><b>[{number}]</b><span>{label}</span></div>",
                        unsafe_allow_html=True)
    if answer.passages:
        with st.expander("Explorer les passages retrouvés"):
            for number, result in enumerate(answer.passages, start=1):
                mark = " · cité dans la réponse" if number in answer.cited else ""
                st.markdown(f"**[{number}] {reference(result.chunk)}**{mark}")
                st.caption(f"Score de similarité : {result.similarity:.3f}")
                st.text(result.chunk.text)


BRAND = "<div class='brand display'><span>✳</span>FST Assistant</div>"


def ask_later(prompt):
    st.session_state.pending_question = prompt


def render_welcome(n_documents, n_passages):
    st.markdown(BRAND, unsafe_allow_html=True)
    st.markdown(f"""<div class="hero"><div>
<h1>Le savoir de votre faculté, à portée de question.</h1>
<p>Formations, règlements, stages : posez votre question à la FSTE et vérifiez chaque réponse grâce à ses sources.</p>
</div><div class="leaf"><b>{n_documents}</b><small>documents consultables<br>{n_passages} passages indexés</small></div></div>""",
                unsafe_allow_html=True)
    st.markdown("### Par où commencer ?")
    topics = [
        ("🎓", "Formations", "Filières, accès et programmes", "Quelles formations propose la faculté ?"),
        ("📖", "Règlements", "Scolarité et évaluation", "Quelles sont les modalités d'évaluation ?"),
        ("🧭", "Stages", "Conventions, PFA et PFE", "Quels documents faut-il pour un stage PFE ?"),
        ("🌿", "Vie étudiante", "Guide pratique de la faculté", "Que contient le guide de l'étudiant ?"),
    ]
    for i, (col, (icon, title, desc, prompt)) in enumerate(zip(st.columns(4), topics)):
        col.button(f"{icon}\n\n**{title}**\n\n{desc}", key=f"topic_{i}",
                   on_click=ask_later, args=(prompt,), use_container_width=True)
    st.markdown("### Questions fréquentes")
    prompts = [
        "Quels sont les modules de la filière ILIA ?",
        "Quelles sont les conditions d'accès au cycle ingénieur ?",
    ]
    for i, (col, prompt) in enumerate(zip(st.columns(2), prompts)):
        col.button(prompt, key=f"prompt_{i}", on_click=ask_later, args=(prompt,),
                   use_container_width=True)


try:
    pipeline = load_pipeline()
except Exception as error:
    logging.exception("Initialisation impossible")
    st.error("Impossible de préparer l'assistant. Vérifiez que l'index existe et que les dépendances sont installées.")
    with st.expander("Détails techniques"):
        st.code(f"{type(error).__name__}: {error}")
    st.stop()

st.session_state.setdefault("history", [])
st.session_state.setdefault("pending_question", None)
documents = {chunk.source: chunk.title for chunk in pipeline.retriever.store.chunks}

with st.sidebar:
    st.markdown(BRAND, unsafe_allow_html=True)
    st.markdown("#### Affiner la recherche")
    sources = st.multiselect("Documents à consulter", list(documents), format_func=documents.get,
                             placeholder="Tous les documents")
    k = st.slider("Nombre de passages", 1, 10, TOP_K)
    st.markdown("---")
    st.caption(f"Modèle de génération · {GROQ_MODEL}")
    st.caption("Les questions et les passages récupérés sont transmis à l'API Groq. Évitez de saisir des informations personnelles.")
    if st.button("＋ Nouvelle conversation", use_container_width=True):
        st.session_state.history = []
        st.session_state.pending_question = None
        st.rerun()

if not st.session_state.history and not st.session_state.pending_question:
    render_welcome(len(documents), len(pipeline.retriever.store.chunks))
else:
    st.markdown(BRAND, unsafe_allow_html=True)

for old_question, old_answer in st.session_state.history:
    with st.chat_message("user", avatar="🎓"):
        st.markdown(old_question)
    with st.chat_message("assistant", avatar="🌿"):
        show_answer(old_answer)

typed_question = st.chat_input("Posez votre question sur la FSTE…")
question = typed_question or st.session_state.pending_question
if question:
    st.session_state.pending_question = None
    with st.chat_message("user", avatar="🎓"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🌿"):
        try:
            with st.spinner("Je recherche dans les documents de la faculté…"):
                answer = pipeline.ask(question, k=k, sources=sources)
        except Exception as error:
            logging.exception("Erreur pendant la réponse")
            st.error("Une erreur technique est survenue. Vérifiez la connexion, la clé API ou réessayez.")
            with st.expander("Détails techniques"):
                st.code(f"{type(error).__name__}: {error}")
        else:
            show_answer(answer)
            st.session_state.history.append((question, answer))

st.markdown("<div class='footer-note'>FST Assistant · Des réponses documentées, à vérifier à partir des sources citées.</div>",
            unsafe_allow_html=True)