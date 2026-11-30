"""Train and evaluate a separate, synthetic 5,000-example school candidate.

The deployed Balagh model is never overwritten by this script.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "balagh_scolaire_synthetique_5000.csv"
MODEL_OUT = ROOT / "artifacts" / "tfidf_logreg_scolaire_5000_candidate.joblib"
LABELS = ["mineur", "modere", "grave", "a_verifier", "hors_incident"]
ACTIVE_MODEL = ROOT / "artifacts" / "tfidf_logreg_scolaire_prototype.joblib"


def make_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(strip_accents="unicode", lowercase=True,
                                  ngram_range=(1, 2), min_df=1,
                                  sublinear_tf=True, max_features=50000)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced",
                                           random_state=42)),
    ])


def main() -> None:
    with DATASET.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"texte", "niveau_annotation_ia", "scenario", "annotation_source", "origine"}
    if len(rows) != 5000 or not rows or not required.issubset(rows[0]):
        raise ValueError("Le corpus doit contenir 5 000 lignes et les colonnes attendues.")
    if any(row["origine"] != "fictif" or row["annotation_source"] != "annotation_ia"
           for row in rows):
        raise ValueError("Toutes les lignes doivent être fictives et annotées par IA.")
    if any(row.get("niveau_valide", "").strip() or row.get("validation_humaine", "").strip()
           for row in rows):
        raise ValueError("Le candidat n'accepte pas de données prétendument validées.")

    texts = [row["texte"] for row in rows]
    labels = [row["niveau_annotation_ia"] for row in rows]
    groups = [row["scenario"] for row in rows]
    if set(labels) != set(LABELS) or len(set(texts)) != 5000:
        raise ValueError("Classes inattendues ou exemples dupliqués.")
    group_labels: dict[str, str] = {}
    for row in rows:
        prior = group_labels.setdefault(row["scenario"], row["niveau_annotation_ia"])
        if prior != row["niveau_annotation_ia"]:
            raise ValueError("Une famille de scénarios contient plusieurs étiquettes.")

    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(split.split(texts, labels, groups))
    train_groups = {groups[i] for i in train_idx}
    test_groups = {groups[i] for i in test_idx}
    if train_groups & test_groups:
        raise RuntimeError("Fuite de familles de scénarios entre apprentissage et test.")

    evaluation_model = make_model().fit(
        [texts[i] for i in train_idx], [labels[i] for i in train_idx],
    )
    expected = [labels[i] for i in test_idx]
    predicted = evaluation_model.predict([texts[i] for i in test_idx])
    precision, recall, f1, support = precision_recall_fscore_support(
        expected, predicted, labels=LABELS, zero_division=0,
    )
    per_class = {
        label: {"precision": float(precision[i]), "recall": float(recall[i]),
                "f1": float(f1[i]), "support": int(support[i])}
        for i, label in enumerate(LABELS)
    }

    # The evaluation above stays untouched; the saved candidate is refit on all
    # synthetic examples for later review, but is not selected by the app.
    candidate = make_model().fit(texts, labels)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": candidate,
        "labels": LABELS,
        "artifact_type": "candidate_ai_annotated_synthetic_5000",
        "experimental_synthetic_data": True,
        "deployed_in_balagh": False,
        "training_rows": len(rows),
        "training_data": str(DATASET.relative_to(ROOT)),
    }, MODEL_OUT)

    metrics = {
        "candidate_model": str(MODEL_OUT.relative_to(ROOT)),
        "candidate_status": "trained but not deployed; current app model preserved",
        "active_model_path": str(ACTIVE_MODEL.relative_to(ROOT)),
        "training_data": str(DATASET.relative_to(ROOT)),
        "rows_total": len(rows),
        "class_distribution_total": dict(Counter(labels)),
        "scenario_families_total": len(set(groups)),
        "split": "one 80/20 StratifiedGroupKFold holdout, grouped by event family",
        "train_rows": len(train_idx),
        "test_rows": len(test_idx),
        "train_scenario_families": len(train_groups),
        "test_scenario_families": len(test_groups),
        "scenario_overlap": len(train_groups & test_groups),
        "class_distribution_test": dict(Counter(expected)),
        "accuracy": float(accuracy_score(expected, predicted)),
        "precision_macro": float(np.mean(precision)),
        "recall_macro": float(np.mean(recall)),
        "f1_macro": float(np.mean(f1)),
        "f1_weighted": float(np.average(f1, weights=support)),
        "per_class": per_class,
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(expected, predicted, labels=LABELS).tolist(),
        "classification_report": classification_report(
            expected, predicted, labels=LABELS, output_dict=True, zero_division=0,
        ),
        "annotation_source": "annotation_ia; aucune validation humaine",
        "evaluation_warning": (
            "Mesures sur exemples synthétiques et labels générés par IA. Elles ne prédisent "
            "pas la performance sur de vrais signalements et ne sont pas directement "
            "comparables à l'évaluation du corpus de 196 exemples."
        ),
    }
    metrics_path = MODEL_OUT.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Modèle actif conservé : {ACTIVE_MODEL}")
    print(f"Candidat séparé : {MODEL_OUT}")


if __name__ == "__main__":
    main()
