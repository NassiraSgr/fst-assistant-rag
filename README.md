# FST Assistant — Assistant documentaire intelligent pour la FST Errachidia

FST Assistant est un chatbot documentaire basé sur la génération augmentée par récupération (RAG). Il permet aux étudiants de poser des questions en langage naturel sur les formations, les programmes pédagogiques, les règlements universitaires et les stages de la Faculté des Sciences et Techniques d'Errachidia.

L'objectif est de fournir des réponses fondées sur les documents du corpus, accompagnées de références permettant de retrouver les sources.

## Fonctionnalités

- Questions-réponses en langage naturel sur le corpus universitaire.
- Recherche sémantique avec des embeddings multilingues.
- Recherche hybride combinant recherche vectorielle et BM25.
- Filtrage des résultats selon la filière mentionnée dans la question.
- Génération des réponses avec un modèle de langage accessible via Groq.
- Citations associées aux passages documentaires.
- Mécanisme d'abstention lorsque les documents ne permettent pas de répondre.
- Évaluation de la qualité de la recherche et des réponses.

## Architecture

```text
Documents PDF / TXT
        |
        v
Extraction et nettoyage
        |
        v
Découpage en chunks
        |
        v
Embeddings multilingues
        |
        v
Index vectoriel FAISS
        |
        v
Question de l'étudiant
        |
        v
Recherche hybride
(Vectorielle + BM25)
        |
        v
Sélection des passages pertinents
        |
        v
Génération avec Groq
        |
        v
Réponse avec références
```

## Technologies utilisées

- Python
- Streamlit
- Sentence Transformers
- multilingual-e5-small
- FAISS
- BM25
- Groq API
- PyMuPDF

## Structure du projet

```text
RAG_Project/
├── app.py
├── index.py
├── search.py
├── requirements.txt
├── pyproject.toml
├── uv.lock
├── .env.example
├── config.toml
├── data/
│   └── corpus/
│       ├── national/
│       └── official_site/
├── evaluation/
│   ├── test_questions.json
│   └── evaluate.py
└── src/
    ├── config.py
    ├── document_loader.py
    ├── text_splitter.py
    ├── embeddings.py
    ├── vector_store.py
    ├── retriever.py
    ├── generator.py
    └── rag_pipeline.py
```

## Installation

### 1. Cloner le dépôt

```bash
git clone <URL_DU_DEPOT>
cd RAG_Project
```

### 2. Créer un environnement virtuel

```bash
python -m venv .venv
```

Windows :

```powershell
.venv\Scripts\activate
```

Linux / macOS :

```bash
source .venv/bin/activate
```

### 3. Installer les dépendances

```bash
pip install -r requirements.txt
```

### 4. Configurer la clé API Groq

Créer le fichier `.env` à partir de `.env.example` :

Windows :

```powershell
Copy-Item .env.example .env
```

Linux / macOS :

```bash
cp .env.example .env
```

Ajouter ensuite votre clé API :

```env
GROQ_API_KEY=votre_cle_api
```

Ne jamais publier le fichier `.env`.

### 5. Préparer l'index documentaire

Après avoir placé les documents autorisés dans `data/corpus/`, exécuter :

```bash
python index.py
```

Cette commande extrait les documents, les découpe en passages, calcule les embeddings et construit l'index FAISS dans `data/index/`.

### 6. Lancer l'application

```bash
streamlit run app.py
```

## Recherche depuis le terminal

Il est également possible d'effectuer une recherche documentaire directement depuis le terminal :

```bash
python search.py "Comment valider une année en LST ?"
```

## Évaluation

Le projet comprend un ensemble de questions de test et un script permettant d'évaluer la recherche documentaire.

Recherche uniquement :

```bash
python -m evaluation.evaluate --retrieval-only
```

Comparaison de plusieurs valeurs de k :

```bash
python -m evaluation.evaluate --compare-k
```

Évaluation complète avec génération :

```bash
python -m evaluation.evaluate
```

Les résultats sont enregistrés localement dans `evaluation/resultats.csv`.

## Configuration

Les paramètres principaux sont centralisés dans `src/config.py` :

- Modèle d'embeddings.
- Taille des chunks.
- Overlap.
- Nombre de passages récupérés.
- Seuil minimal de similarité.
- Modèle de génération.

Certaines valeurs peuvent être personnalisées avec les variables d'environnement.

## Limites

- La qualité des réponses dépend de la qualité et de la couverture du corpus documentaire.
- Les documents PDF scannés nécessitant de l'OCR ne sont pas pris en charge par le processus actuel.
- Une citation valide ne garantit pas à elle seule que le passage justifie parfaitement toute l'affirmation.
- Les questions et les passages récupérés sont transmis au service Groq pour la génération des réponses.


**Faculté des Sciences et Techniques d'Errachidia**.