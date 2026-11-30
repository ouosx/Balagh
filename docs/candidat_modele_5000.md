# Corpus synthétique de 5 000 signalements — candidat expérimental

## Fichiers

- Corpus : `data/balagh_scolaire_synthetique_5000.csv`
- Provenance et répartition : `data/balagh_scolaire_synthetique_5000.manifest.json`
- Génération reproductible : `scripts/generate_school_corpus_5000.py`
- Entraînement et évaluation : `scripts/train_school_5000_candidate.py`
- Candidat entraîné : `artifacts/tfidf_logreg_scolaire_5000_candidate.joblib`
- Métriques : `artifacts/tfidf_logreg_scolaire_5000_candidate.metrics.json`
- Grid Search : `scripts/grid_search_school_5000.py`
- Candidat réglé : `artifacts/tfidf_logreg_scolaire_5000_gridsearch_candidate.joblib`
- Métriques du Grid Search : `artifacts/tfidf_logreg_scolaire_5000_gridsearch_candidate.metrics.json`
- Copie active dans Balagh : `artifacts/tfidf_logreg_scolaire_5000_deployed.joblib`

Pour régénérer le corpus et le candidat depuis la racine du dépôt :

```bash
.venv/bin/python scripts/generate_school_corpus_5000.py
.venv/bin/python scripts/train_school_5000_candidate.py
.venv/bin/python scripts/grid_search_school_5000.py
```

## Constitution du corpus

Les 5 000 textes sont entièrement synthétiques, répartis en cinq classes égales
(1 000 textes chacune). Ils sont construits à partir de 100 familles de scénarios,
50 formulations par famille. Les champs indiquent `origine=fictif` et
`annotation_source=annotation_ia`; `niveau_valide` et `validation_humaine` sont
vides. Les annotations et scores de confiance sont provisoires et non calibrés.

## Évaluation

Le découpage conserve chaque famille de scénario dans un seul ensemble : 4 000
textes pour l'entraînement et 1 000 pour le test, sans chevauchement de familles.
Sur ce test synthétique, le candidat obtient une accuracy de 67,0 %, une précision
macro de 69,3 %, un rappel macro de 67,0 % et un F1 macro de 66,6 %. Le F1 est
notamment faible pour `a_verifier` (32,6 %), ce qui montre que davantage de
variété et une relecture humaine sont nécessaires pour cette catégorie.

Un Grid Search supplémentaire a comparé 48 configurations TF--IDF (mots ou
groupes de caractères, tailles de n-grammes, seuil de fréquence et régularisation).
La sélection s'est faite par validation croisée groupée en quatre plis, uniquement
sur les 4 000 textes d'entraînement. Le modèle retenu utilise des n-grammes de
caractères `char_wb` de taille 2 à 5, `min_df=2` et `C=1`. Sur le même test
réservé de 1 000 textes, son accuracy est de 70,9 % et son F1 macro de 71,5 %,
soit 3,9 points d'accuracy de plus que la configuration de départ. Il reste sous
l'objectif de 75 %. Le F1 de `a_verifier` monte à 48,0 %, tandis que celui de
`hors_incident` est de 70,9 %; les erreurs restent notables. L'écart-type de
l'accuracy de validation croisée est d'environ 10,4 points, ce qui montre une
forte variabilité entre plis.

Le candidat réglé est entraîné sur les seuls 4 000 exemples d'entraînement; les
1 000 exemples de test ne sont pas inclus dans son fichier modèle. Les résultats
du test servent à rendre compte de cette configuration et ne doivent pas guider
un nouveau réglage sur ce même jeu.

Ces métriques mesurent l'accord avec des annotations générées par IA sur des
formulations artificielles. Elles ne prédisent pas la performance sur de vrais
signalements. Elles ne sont pas directement comparables aux 65 % mesurés par le
premier modèle sur son test séparé de 40 textes.

## Modèle actuellement utilisé par Balagh

Le candidat réglé par Grid Search est maintenant chargé par Balagh depuis
`artifacts/tfidf_logreg_scolaire_5000_deployed.joblib`. Cette copie contient le
même pipeline que `artifacts/tfidf_logreg_scolaire_5000_gridsearch_candidate.joblib`;
elle a été créée pour identifier explicitement le modèle actif. Le premier modèle,
entraîné sur le corpus combiné filtré de 196 exemples, est conservé intact dans
`artifacts/tfidf_logreg_scolaire_prototype.joblib`.

Le modèle actif reste expérimental : son accuracy de 70,9 % est mesurée uniquement
sur un test synthétique dont les étiquettes ont été annotées par IA, et elle
n'atteint pas l'objectif de 75 %. Elle ne représente pas sa performance sur de
vrais signalements. Les règles de sécurité prioritaires, le seuil de confiance
et le repli sur les règles locales restent actifs; l'analyse de sentiment reste
informative et séparée de la gravité. Toute orientation doit être vérifiée par
une personne compétente.
