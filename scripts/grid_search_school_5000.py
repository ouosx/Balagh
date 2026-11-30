"""Tune a separate school-model candidate without touching Balagh's active model.

The fixed grouped test fold is opened only after the Grid Search has selected
parameters using the other 80% of the 5,000 synthetic examples.
"""
from __future__ import annotations

import csv
import json
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "balagh_scolaire_synthetique_5000.csv"
BASELINE_METRICS = ROOT / "artifacts" / "tfidf_logreg_scolaire_5000_candidate.metrics.json"
MODEL_OUT = ROOT / "artifacts" / "tfidf_logreg_scolaire_5000_gridsearch_candidate.joblib"
LABELS = ["mineur", "modere", "grave", "a_verifier", "hors_incident"]
ACTIVE_MODEL = ROOT / "artifacts" / "tfidf_logreg_scolaire_5000_deployed.joblib"


def main() -> None:
    with DATASET.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 5000:
        raise ValueError(f"Le corpus attendu contient 5 000 textes, reçu : {len(rows)}")
    if any(row["origine"] != "fictif" or row["annotation_source"] != "annotation_ia"
           for row in rows):
        raise ValueError("Le corpus doit rester fictif et annoté par IA.")

    texts = [row["texte"] for row in rows]
    labels = [row["niveau_annotation_ia"] for row in rows]
    groups = [row["scenario"] for row in rows]
    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(outer_cv.split(texts, labels, groups))
    train_groups = {groups[i] for i in train_idx}
    test_groups = {groups[i] for i in test_idx}
    if train_groups & test_groups:
        raise RuntimeError("Fuite de groupes de scénarios dans le découpage externe.")

    train_texts = [texts[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    train_scenarios = [groups[i] for i in train_idx]
    test_texts = [texts[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(strip_accents="unicode", lowercase=True,
                                  sublinear_tf=True, max_features=50000)),
        ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced",
                                           random_state=42)),
    ])
    parameter_grid = [
        {
            "tfidf__analyzer": ["word"],
            "tfidf__ngram_range": [(1, 1), (1, 2), (1, 3)],
            "tfidf__min_df": [1, 2],
            "tfidf__max_features": [30000, 50000],
            "classifier__C": [0.5, 1.0, 2.0],
        },
        {
            "tfidf__analyzer": ["char_wb"],
            "tfidf__ngram_range": [(2, 5), (3, 5)],
            "tfidf__min_df": [2],
            "tfidf__max_features": [30000, 50000],
            "classifier__C": [0.5, 1.0, 2.0],
        },
    ]
    inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=2026)
    search = GridSearchCV(
        pipeline, parameter_grid, scoring="accuracy", cv=inner_cv,
        n_jobs=2, refit=True, return_train_score=False, verbose=1,
    )
    started = time.time()
    search.fit(train_texts, train_labels, groups=train_scenarios)
    elapsed = time.time() - started

    best_model = search.best_estimator_
    predicted = best_model.predict(test_texts)
    precision, recall, f1, support = precision_recall_fscore_support(
        test_labels, predicted, labels=LABELS, zero_division=0,
    )
    per_class = {
        label: {"precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i])}
        for i, label in enumerate(LABELS)
    }
    result_order = np.argsort(search.cv_results_["rank_test_score"])
    top_results = []
    for i in result_order[:10]:
        top_results.append({
            "rank": int(search.cv_results_["rank_test_score"][i]),
            "mean_cv_accuracy": float(search.cv_results_["mean_test_score"][i]),
            "std_cv_accuracy": float(search.cv_results_["std_test_score"][i]),
            "params": search.cv_results_["params"][i],
        })

    # Refit selected settings on the complete 4,000-row training partition only.
    # The test groups remain absent from the saved model.
    final_train_model = Pipeline(best_model.steps).fit(train_texts, train_labels)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": final_train_model,
        "labels": LABELS,
        "artifact_type": "grid_search_candidate_ai_annotated_synthetic_5000",
        "experimental_synthetic_data": True,
        "deployed_in_balagh": False,
        "training_rows": len(train_idx),
        "test_rows_not_used_for_fit": len(test_idx),
        "training_data": str(DATASET.relative_to(ROOT)),
        "best_params": search.best_params_,
    }, MODEL_OUT)

    metrics = {
        "candidate_model": str(MODEL_OUT.relative_to(ROOT)),
        "candidate_status": "Grid Search tuned; this candidate artifact is not automatically deployed",
        "active_model_path": str(ACTIVE_MODEL.relative_to(ROOT)),
        "data": str(DATASET.relative_to(ROOT)),
        "outer_split": "fixed 80/20 StratifiedGroupKFold by scenario family, random_state=42",
        "inner_validation": "4-fold StratifiedGroupKFold by scenario family, random_state=2026",
        "scoring_for_selection": "accuracy",
        "parameter_combinations": len(search.cv_results_["params"]),
        "fit_seconds": round(elapsed, 2),
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "train_scenario_families": len(train_groups),
        "test_scenario_families": len(test_groups),
        "scenario_overlap": len(train_groups & test_groups),
        "class_distribution_test": dict(Counter(test_labels)),
        "best_cv_accuracy": float(search.best_score_),
        "best_params": search.best_params_,
        "top_10_cv_results": top_results,
        "heldout_accuracy": float(accuracy_score(test_labels, predicted)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "f1_weighted": float(np.average(f1, weights=support)),
        "per_class": per_class,
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(test_labels, predicted, labels=LABELS).tolist(),
        "classification_report": classification_report(
            test_labels, predicted, labels=LABELS, output_dict=True, zero_division=0,
        ),
        "baseline_same_holdout_accuracy": None,
        "annotation_source": "annotation_ia; aucune validation humaine",
        "evaluation_warning": (
            "Le jeu de test contient uniquement des textes synthétiques. Les métriques ne "
            "mesurent pas la performance sur des signalements réels et la cible de 75 % "
            "ne peut pas être affirmée sur cette base."
        ),
    }
    if BASELINE_METRICS.exists():
        baseline = json.loads(BASELINE_METRICS.read_text(encoding="utf-8"))
        if baseline.get("test_rows") == len(test_idx) and baseline.get("scenario_overlap") == 0:
            metrics["baseline_same_holdout_accuracy"] = baseline.get("accuracy")
            metrics["baseline_same_holdout_f1_macro"] = baseline.get("f1_macro")
    metrics_path = MODEL_OUT.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
