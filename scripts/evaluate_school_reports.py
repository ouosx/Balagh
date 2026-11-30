"""Evaluate a school TF-IDF candidate on separate, human-labeled reports."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LABELS = ["mineur", "modere", "grave"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV avec colonnes texte,niveau")
    parser.add_argument("--model", type=Path,
                        default=Path("artifacts/tfidf_logreg_scolaire.joblib"))
    parser.add_argument("--out", type=Path,
                        default=Path("artifacts/validation_scolaire.metrics.json"))
    parser.add_argument("--threshold", type=float, default=0.80,
                        help="Seuil exploratoire de confiance pour s'abstenir")
    args = parser.parse_args()
    if not 0 < args.threshold <= 1:
        parser.error("--threshold doit être entre 0 et 1")

    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"texte", "niveau"}.issubset(rows[0]):
        parser.error("Le CSV doit contenir des lignes et les colonnes texte,niveau")
    invalid = sorted({row["niveau"] for row in rows} - set(LABELS))
    if invalid:
        parser.error(f"Niveaux inconnus: {invalid}; attendus: {LABELS}")
    if any(not row["texte"].strip() for row in rows):
        parser.error("Chaque ligne doit avoir un texte non vide")

    pipeline = joblib.load(args.model)["pipeline"]
    texts = [row["texte"] for row in rows]
    expected = [row["niveau"] for row in rows]
    probabilities = pipeline.predict_proba(texts)
    predictions = pipeline.classes_[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    accepted = [i for i, score in enumerate(confidence) if score >= args.threshold]
    result = {
        "rows": len(rows),
        "class_distribution": {label: expected.count(label) for label in LABELS},
        "accuracy": accuracy_score(expected, predictions),
        "macro_f1": f1_score(expected, predictions, labels=LABELS, average="macro"),
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(expected, predictions, labels=LABELS).tolist(),
        "classification_report": classification_report(
            expected, predictions, labels=LABELS, output_dict=True, zero_division=0,
        ),
        "abstention": {
            "confidence_threshold": args.threshold,
            "coverage": len(accepted) / len(rows),
            "accuracy_on_accepted": accuracy_score(
                [expected[i] for i in accepted], [predictions[i] for i in accepted]
            ) if accepted else None,
        },
        "note": "Ce rapport ne contient pas les textes; vérification humaine requise.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Métriques sauvegardées dans {args.out}; aucun texte n'est inclus.")


if __name__ == "__main__":
    main()
