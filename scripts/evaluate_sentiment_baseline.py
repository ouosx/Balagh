"""Evaluate the existing sentiment model as a deliberately naive severity baseline.

The star-to-severity mapping is not native to nlptown and is not a validated
severity model. This script exists only to quantify how poorly that shortcut
performs against the exact grouped test split used by the TF-IDF prototype.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from transformers import pipeline

from train_and_evaluate_school_model import (
    LABELS, MIN_ANNOTATION_CONFIDENCE, make_model,
)

SENTIMENT_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"
ORDERED_LABELS = {"mineur", "modere", "grave"}


def star_to_severity(star_label: str) -> str:
    stars = int(star_label.split()[0])
    if stars <= 2:
        return "grave"
    if stars == 3:
        return "modere"
    return "mineur"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path,
                        default=Path("data/balagh_scolaire_annote_ia.csv"))
    parser.add_argument("--out", type=Path,
                        default=Path("artifacts/nlptown_sentiment_baseline.metrics.json"))
    args = parser.parse_args()

    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    eligible = [row for row in rows
                if row["accord_seconde_passe"] == "true"
                and row["cas_ambigu"] == "false"
                and float(row["confiance_annotation_ia"]) >= MIN_ANNOTATION_CONFIDENCE]
    texts = [row["texte"] for row in eligible]
    gold = [row["niveau_annotation_ia"] for row in eligible]
    groups = [row["scenario"] for row in eligible]
    train_idx, test_idx = next(StratifiedGroupKFold(
        n_splits=5, shuffle=True, random_state=42,
    ).split(texts, gold, groups))

    # Fit the TF-IDF baseline on this exact split to compare both methods on
    # both the full five-class test and the three ordered severity classes.
    tfidf = make_model().fit([texts[i] for i in train_idx], [gold[i] for i in train_idx])
    test_texts = [texts[i] for i in test_idx]
    test_gold = [gold[i] for i in test_idx]
    tfidf_predictions = tfidf.predict(test_texts).tolist()

    sentiment = pipeline(
        "sentiment-analysis", model=SENTIMENT_MODEL, device=-1,
    )
    star_results = sentiment(test_texts, truncation=True, batch_size=8)
    stars = [int(result["label"].split()[0]) for result in star_results]
    sentiment_predictions = [star_to_severity(result["label"]) for result in star_results]

    ordered_indices = [i for i, label in enumerate(test_gold) if label in ORDERED_LABELS]
    ordered_gold = [test_gold[i] for i in ordered_indices]
    ordered_tfidf = [tfidf_predictions[i] for i in ordered_indices]
    ordered_sentiment = [sentiment_predictions[i] for i in ordered_indices]
    train_groups = {groups[i] for i in train_idx}
    test_groups = {groups[i] for i in test_idx}

    metrics = {
        "sentiment_model": SENTIMENT_MODEL,
        "test_rows": len(test_idx),
        "test_scenario_groups": len(test_groups),
        "scenario_overlap": len(train_groups & test_groups),
        "gold_distribution": dict(Counter(test_gold)),
        "star_distribution": {str(i): stars.count(i) for i in range(1, 6)},
        "star_to_severity_mapping": {
            "1-2 stars": "grave", "3 stars": "modere", "4-5 stars": "mineur",
        },
        "tfidf_accuracy_all_5_classes": accuracy_score(test_gold, tfidf_predictions),
        "sentiment_mapped_accuracy_all_5_classes": accuracy_score(
            test_gold, sentiment_predictions,
        ),
        "ordered_severity_rows": len(ordered_indices),
        "ordered_severity_coverage_of_test": len(ordered_indices) / len(test_idx),
        "tfidf_accuracy_on_same_ordered_rows": accuracy_score(ordered_gold, ordered_tfidf),
        "sentiment_mapped_accuracy_on_same_ordered_rows": accuracy_score(
            ordered_gold, ordered_sentiment,
        ),
        "sentiment_mapped_confusion_matrix_labels": LABELS,
        "sentiment_mapped_confusion_matrix": confusion_matrix(
            test_gold, sentiment_predictions, labels=LABELS,
        ).tolist(),
        "warning": (
            "La conversion des étoiles en gravité est arbitraire et externe au modèle. "
            "Le modèle de sentiment ne prédit nativement ni a_verifier ni hors_incident; "
            "ces chiffres ne constituent pas une comparaison équitable de deux modèles "
            "de gravité et n'indiquent pas la performance sur des incidents réels."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Métriques écrites dans {args.out}")


if __name__ == "__main__":
    main()
