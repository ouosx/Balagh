"""Train and evaluate a TF-IDF/logistic-regression Balagh baseline.

The evaluation split is grouped by scenario so template families do not leak
between training and validation. The scenario column is never a model feature.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nlp.nlp_service import assess_keywords

MUNICIPAL_LABELS = ["faible", "moyen", "élevé"]
SCHOOL_LABELS = ["mineur", "modere", "grave"]
LABELS = MUNICIPAL_LABELS
LEVEL_TO_LABEL = {1: "faible", 2: "moyen", 3: "élevé"}


def load_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"texte", "niveau", "scenario"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"CSV attendu avec les colonnes {sorted(required)}")
    invalid = [r["niveau"] for r in rows
               if r["niveau"] not in MUNICIPAL_LABELS + SCHOOL_LABELS]
    if invalid:
        raise ValueError(f"Catégories inconnues: {sorted(set(invalid))}")
    return rows


def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            strip_accents="unicode", lowercase=True,
            ngram_range=(1, 2), min_df=2, max_features=100_000,
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(
            max_iter=300, class_weight="balanced", random_state=42,
        )),
    ])


def evaluate_rules(texts, expected):
    predicted = []
    for text in texts:
        level, _, _ = assess_keywords(text)
        predicted.append(LEVEL_TO_LABEL.get(level, "à_vérifier"))
    covered = [i for i, label in enumerate(predicted) if label != "à_vérifier"]
    return {
        "coverage": len(covered) / len(expected),
        "accuracy_on_covered": accuracy_score(
            [expected[i] for i in covered], [predicted[i] for i in covered]
        ) if covered else None,
        "predicted_distribution": {label: predicted.count(label) for label in LABELS + ["à_vérifier"]},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = load_rows(args.csv)
    observed_labels = {row["niveau"] for row in rows}
    if observed_labels <= set(MUNICIPAL_LABELS):
        LABELS[:] = MUNICIPAL_LABELS
        LEVEL_TO_LABEL.clear()
        LEVEL_TO_LABEL.update({1: "faible", 2: "moyen", 3: "élevé"})
        domain = "municipal"
    elif observed_labels <= set(SCHOOL_LABELS):
        LABELS[:] = SCHOOL_LABELS
        LEVEL_TO_LABEL.clear()
        LEVEL_TO_LABEL.update({1: "mineur", 2: "modere", 3: "grave"})
        domain = "scolaire"
    else:
        raise ValueError("Le CSV ne doit contenir qu'une seule famille de catégories.")
    if observed_labels != set(LABELS):
        raise ValueError(f"Le CSV doit contenir les trois catégories {LABELS}.")
    if args.out is None:
        args.out = Path(f"artifacts/tfidf_logreg_{domain}.joblib")
    texts = [row["texte"] for row in rows]
    labels = [row["niveau"] for row in rows]
    groups = [row["scenario"] for row in rows]

    splitter = GroupKFold(n_splits=3)
    predictions = [None] * len(texts)
    confidence = [None] * len(texts)
    fold_summaries = []
    overlap_count = 0
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(texts, labels, groups), start=1):
        model = make_model()
        train_groups = {groups[i] for i in train_idx}
        valid_groups = {groups[i] for i in valid_idx}
        overlap_count += len(train_groups.intersection(valid_groups))
        model.fit([texts[i] for i in train_idx], [labels[i] for i in train_idx])
        fold_predictions = model.predict([texts[i] for i in valid_idx])
        fold_confidence = model.predict_proba([texts[i] for i in valid_idx]).max(axis=1)
        for i, prediction, score in zip(valid_idx, fold_predictions, fold_confidence):
            predictions[i] = prediction
            confidence[i] = float(score)
        fold_summaries.append({
            "fold": fold,
            "train_scenarios": len(train_groups),
            "validation_scenarios": len(valid_groups),
            "train_rows": len(train_idx),
            "validation_rows": len(valid_idx),
            "accuracy": accuracy_score([labels[i] for i in valid_idx], fold_predictions),
            "macro_f1": f1_score([labels[i] for i in valid_idx], fold_predictions,
                                  labels=LABELS, average="macro"),
        })
    expected = labels
    validation_groups = set(groups)
    overlaps = overlap_count

    report = {
        "rows": len(rows),
        "scenario_groups": len(set(groups)),
        "evaluation": "3-fold grouped cross-validation by scenario",
        "train_rows_min_per_fold": min(fold["train_rows"] for fold in fold_summaries),
        "train_rows_max_per_fold": max(fold["train_rows"] for fold in fold_summaries),
        "validation_rows_min_per_fold": min(fold["validation_rows"] for fold in fold_summaries),
        "validation_rows_max_per_fold": max(fold["validation_rows"] for fold in fold_summaries),
        "validation_rows_total": len(texts),
        "scenarios_total": len(validation_groups),
        "scenario_overlap_total_across_folds": overlaps,
        "folds": fold_summaries,
        "class_distribution": {label: labels.count(label) for label in LABELS},
        "tfidf_logistic_regression": {
            "accuracy": accuracy_score(expected, predictions),
            "macro_f1": f1_score(expected, predictions, labels=LABELS, average="macro"),
            "confusion_matrix_labels": LABELS,
            "confusion_matrix": confusion_matrix(expected, predictions, labels=LABELS).tolist(),
            "classification_report": classification_report(
                expected, predictions, labels=LABELS, output_dict=True, zero_division=0,
            ),
        },
        "selective_prediction": {},
        "current_keyword_rules_sample": {},
    }
    for threshold in (0.50, 0.60, 0.70, 0.80, 0.90):
        kept = [i for i, score in enumerate(confidence) if score >= threshold]
        report["selective_prediction"][str(threshold)] = {
            "coverage": len(kept) / len(texts),
            "accuracy_when_not_abstaining": accuracy_score(
                [labels[i] for i in kept], [predictions[i] for i in kept]
            ) if kept else None,
        }
    rules_sample = sorted(random.Random(42).sample(range(len(texts)), min(2000, len(texts))))
    report["current_keyword_rules_sample"] = {
        "rows": len(rules_sample),
        **evaluate_rules([texts[i] for i in rules_sample], [labels[i] for i in rules_sample]),
    }

    # After the held-out evaluation, refit the candidate model on all supplied
    # rows. It remains an offline candidate and is not wired into the web app.
    final_model = make_model().fit(texts, labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final_model, "labels": LABELS}, args.out)
    report["candidate_model_path"] = str(args.out)
    report["warning"] = (
        "Synthetic/template-like scenarios may not represent real reports; "
        "validate on anonymized, human-reviewed real examples before deployment."
    )
    metrics_path = args.out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved candidate: {args.out}")
    print(f"Saved metrics: {metrics_path}")


if __name__ == "__main__":
    main()
