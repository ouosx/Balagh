"""Train an explicitly synthetic school prototype from proposed labels.

This is a technical demonstration only. It is not evidence of real-world
accuracy and must not be used for decisions about students.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

SOURCE_TO_SCHOOL = {"faible": "mineur", "moyen": "modere", "élevé": "grave"}
LABELS = ["mineur", "modere", "grave"]


def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(strip_accents="unicode", lowercase=True,
                                  ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=500, class_weight="balanced",
                                           random_state=42)),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path,
                        default=Path("artifacts/tfidf_logreg_scolaire_experimental.joblib"))
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"texte", "scenario", "niveau_propose", "origine"}
    if not rows or not required.issubset(rows[0]):
        parser.error(f"Colonnes requises: {sorted(required)}")
    if any(row["origine"].casefold() != "fictif" for row in rows):
        parser.error("Ce script est réservé au jeu explicitement marqué origine=fictif.")
    if any(row.get("niveau", "").strip() for row in rows):
        parser.error("Ce prototype n'utilise que niveau_propose; niveau validé doit rester vide.")
    if any(not row["texte"].strip() or not row["scenario"].strip() for row in rows):
        parser.error("Chaque ligne doit contenir un texte et un scénario.")
    invalid = sorted({row["niveau_propose"] for row in rows} - set(SOURCE_TO_SCHOOL))
    if invalid:
        parser.error(f"Valeurs inattendues dans niveau_propose: {invalid}")

    texts = [row["texte"] for row in rows]
    labels = [SOURCE_TO_SCHOOL[row["niveau_propose"]] for row in rows]
    groups = [row["scenario"] for row in rows]
    if set(labels) != set(LABELS) or len(set(groups)) < 3:
        parser.error("Il faut les trois niveaux et au moins trois scénarios.")

    splitter = GroupKFold(n_splits=3)
    oof_predictions = [None] * len(rows)
    folds = []
    overlap_total = 0
    for fold, (train_idx, valid_idx) in enumerate(splitter.split(texts, labels, groups), 1):
        model = make_model()
        train_groups = {groups[i] for i in train_idx}
        valid_groups = {groups[i] for i in valid_idx}
        overlap_total += len(train_groups & valid_groups)
        model.fit([texts[i] for i in train_idx], [labels[i] for i in train_idx])
        predicted = model.predict([texts[i] for i in valid_idx])
        for idx, label in zip(valid_idx, predicted):
            oof_predictions[idx] = label
        valid_expected = [labels[i] for i in valid_idx]
        folds.append({
            "fold": fold,
            "train_scenarios": len(train_groups),
            "validation_scenarios": len(valid_groups),
            "accuracy": accuracy_score(valid_expected, predicted),
            "macro_f1": f1_score(valid_expected, predicted, labels=LABELS, average="macro"),
        })

    final_model = make_model().fit(texts, labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final_model, "labels": LABELS,
                 "experimental_synthetic_data": True}, args.out)
    metrics = {
        "rows": len(rows),
        "scenarios": len(set(groups)),
        "label_source": "niveau_propose (fictif, non validé par un humain)",
        "label_mapping": SOURCE_TO_SCHOOL,
        "evaluation": "3-fold cross-validation grouped by scenario",
        "scenario_overlap_total": overlap_total,
        "folds": folds,
        "accuracy": accuracy_score(labels, oof_predictions),
        "macro_f1": f1_score(labels, oof_predictions, labels=LABELS, average="macro"),
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(labels, oof_predictions, labels=LABELS).tolist(),
        "classification_report": classification_report(
            labels, oof_predictions, labels=LABELS, output_dict=True, zero_division=0,
        ),
        "candidate_model": str(args.out),
        "warning": "Prototype synthétique uniquement; aucune valeur de validation réelle.",
    }
    metrics_path = args.out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Candidat expérimental: {args.out}")
    print(f"Métriques: {metrics_path}")


if __name__ == "__main__":
    main()
