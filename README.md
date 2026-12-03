# Balagh

<div align="center">

<img src="static/balagh-logo.svg" alt="Balagh" width="220">

**Aide au triage des signalements disciplinaires scolaires**

[Fonctionnalités](#-fonctionnalites) ·
[Demarrage rapide](#-demarrage-rapide) ·
[Docker](#-avec-docker) ·
[API](#-api) ·
[Modele](#-modele) ·
[Documentation](#-documentation)

</div>

---

## A propos

**Balagh** est un prototype web francophone qui reçoit un signalement scolaire
et propose une orientation indicative sur sa gravité. L'application associe une
interface HTML/CSS/JavaScript, une API Flask, des règles de sécurité locales et
un classifieur TF-IDF avec régression logistique.

> [!IMPORTANT]
> Balagh ne prend aucune décision disciplinaire. Chaque situation doit être
> examinée par une personne compétente, conformément aux procédures locales.

---

## Fonctionnalités

- Analyse des signalements en français
- Classification en niveaux mineur, modéré, grave ou à vérifier
- Détection locale de mots-clés, négations et contextes ambigus
- Règles de protection pour les situations sensibles
- Retour explicatif avec confiance du modèle et motifs détectés
- API JSON accessible depuis l'interface ou une application externe
- Déploiement simplifié avec Docker et Docker Compose

---

## Stack technique

| Composant | Technologie |
|---|---|
| Interface | HTML5, CSS3, JavaScript |
| Backend | Python, Flask |
| Machine learning | scikit-learn, TF-IDF, régression logistique |
| Modèle optionnel | Transformers, PyTorch |
| Serveur production | Gunicorn |
| Conteneurisation | Docker, Docker Compose |

---

## Demarrage rapide

### Prérequis

- Python **3.10** ou supérieur
- `pip`
- Docker Desktop optionnel

### Installation locale

Sous Linux ou macOS :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Sous Windows PowerShell :

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Ouvrez ensuite <http://127.0.0.1:5000/>.

---

## Avec Docker

Construire et démarrer l'application :

```bash
docker compose up --build
```

Accès à l'application : <http://localhost:5000/>

Arrêter les conteneurs :

```bash
docker compose down
```

Construire et lancer uniquement l'image :

```bash
docker build -t balagh .
docker run --rm -p 5000:5000 balagh
```

---

## API

### Vérifier l'état du service

```http
GET /api/health
```

Réponse :

```json
{
  "status": "ok"
}
```

### Analyser un signalement

```http
POST /api/analyze-report
Content-Type: application/json
```

Corps de la requête :

```json
{
  "report_text": "Un élève a frappé son camarade."
}
```

Exemple avec `curl` :

```bash
curl -X POST http://localhost:5000/api/analyze-report \
  -H "Content-Type: application/json" \
  -d "{\"report_text\":\"Un élève a frappé son camarade.\"}"
```

Exemple de réponse simplifiée :

```json
{
  "report_text": "Un élève a frappé son camarade.",
  "disciplinary_level": 3,
  "category": "grave",
  "details": {
    "severity_confidence": 0.91,
    "method": "tfidf_logistic_regression",
    "requires_review": true
  }
}
```

---

## Modele

Le modèle principal est :

`artifacts/tfidf_logreg_scolaire_5000_deployed.joblib`

Il combine des n-grammes de caractères TF-IDF avec une régression logistique
réglée par recherche sur grille.

Sur un test synthétique séparé de 1 000 textes, le candidat obtient environ
**70,9 % d'accuracy** et **71,5 % de F1 macro**. Ces résultats mesurent
l'accord avec des annotations synthétiques provisoires : ils ne garantissent
aucune performance sur de vrais signalements.

L'application conserve également :

- des règles locales pour les cas explicites;
- un mécanisme de repli lorsque la confiance est insuffisante;
- une analyse de sentiment informative mais non décisionnelle;
- des abstentions lorsque le contexte est ambigu.

---

## Structure du projet

```text
Balagh/
├── app.py                  # Application Flask et routes API
├── nlp/
│   └── nlp_service.py      # Analyse, modèle et règles locales
├── templates/
│   └── index.html          # Interface principale
├── static/
│   ├── app.js              # Logique frontend
│   └── style.css           # Styles
├── artifacts/              # Modèles entraînés
├── data/                   # Corpus et manifestes
├── docs/                   # Documentation méthodologique
├── scripts/                # Préparation et entraînement
├── tests/                  # Tests automatisés
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Tests

Depuis un environnement configuré :

```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## Documentation

- `docs/candidat_modele_5000.md` — détail du modèle candidat
- `docs/grille_annotation_scolaire.md` — grille d'annotation
- `docs/grille_triage_scolaire.md` — niveaux de triage
- `reports/rapport_stage_balagh.pdf` — rapport complet
- `reports/rapport_stage_balagh.tex` — source LaTeX du rapport

---

## Sécurité et responsabilités

Balagh est un outil expérimental d'aide à l'orientation. Il ne remplace ni
l'évaluation humaine, ni les procédures de protection, ni les règles propres
à chaque établissement.

Les données de signalement ne doivent pas être utilisées pour prendre une
décision automatisée sans validation humaine.
