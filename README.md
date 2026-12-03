# Balagh — aide au triage des signalements disciplinaires scolaires

Balagh est un prototype web qui reçoit un signalement en français et fournit
une orientation indicative sur sa gravité. Il ne prend pas de décision
disciplinaire : les situations doivent être examinées par une personne
compétente. L’application combine une interface HTML/CSS/JavaScript, une API
Flask et un classifieur TF-IDF avec régression logistique.

## Lancer l’application

Python 3.10 ou plus récent est recommandé. Depuis la racine du dépôt :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

Sous Windows PowerShell, activez l’environnement avec
`.venv\Scripts\Activate.ps1`, puis lancez `python app.py`. Ouvrez ensuite
<http://127.0.0.1:5000/> dans le navigateur. L’API accepte un POST JSON sur
`/api/analyze-report` avec un champ `report_text`.

## Docker

Construisez et démarrez l’application avec Docker Compose :

```bash
docker compose up --build
```

L’application est disponible sur <http://localhost:5000/>. Un contrôle de
santé est exposé sur `/api/health`.

Pour lancer uniquement l’image Docker :

```bash
docker build -t balagh .
docker run --rm -p 5000:5000 balagh
```

## Modèle de gravité

Le modèle principal chargé par l’application est
`artifacts/tfidf_logreg_scolaire_5000_deployed.joblib`. Il utilise des
n-grammes de caractères TF-IDF et une régression logistique, réglés par Grid
Search. Sur un test synthétique séparé de 1 000 textes, il obtient 70,9 %
d’accuracy et 71,5 % de F1 macro. Les détails et la matrice de confusion se
trouvent dans
`artifacts/tfidf_logreg_scolaire_5000_gridsearch_candidate.metrics.json`.

Le jeu de 5 000 exemples est synthétique et annoté par IA. Ces scores mesurent
l’accord avec ces annotations provisoires ; ils ne prédisent pas la performance
sur de vrais signalements. Le modèle est expérimental et ne doit pas guider seul
une décision. Des règles de sécurité et un repli sur les règles locales restent
actifs. L’analyse de sentiment est informative et ne détermine pas la gravité.

Le corpus, son manifeste, les scripts d’entraînement, la grille de triage et
les limites du candidat sont documentés dans `data/` et `docs/`.

## Rapport

Le rapport du projet est disponible dans `reports/rapport_stage_balagh.pdf` ;
sa source LaTeX et les images utilisées sont également fournies.
