"""Train an AI-annotated prototype and evaluate on held-out scenario groups."""
from __future__ import annotations

import argparse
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

LABELS = ["mineur", "modere", "grave", "a_verifier", "hors_incident"]
MIN_ANNOTATION_CONFIDENCE = .65


def make_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(strip_accents="unicode", lowercase=True,
                                  ngram_range=(1, 2), min_df=1,
                                  sublinear_tf=True, max_features=50000)),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced",
                                           random_state=42)),
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path,
                        nargs="?", default=Path("data/balagh_scolaire_annote_ia.csv"))
    parser.add_argument("--out", type=Path,
                        default=Path("artifacts/tfidf_logreg_scolaire_prototype.joblib"))
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    needed = {"texte", "niveau_annotation_ia", "confiance_annotation_ia",
              "cas_ambigu", "accord_seconde_passe", "annotation_source", "origine", "scenario"}
    if not rows or not needed.issubset(rows[0]):
        parser.error(f"Colonnes requises: {sorted(needed)}")
    invalid = sorted({r["niveau_annotation_ia"] for r in rows} - set(LABELS))
    if invalid:
        parser.error(f"Classes inconnues: {invalid}")
    eligible = [r for r in rows
                if r["accord_seconde_passe"] == "true"
                and r["cas_ambigu"] == "false"
                and float(r["confiance_annotation_ia"]) >= MIN_ANNOTATION_CONFIDENCE]
    if not eligible:
        parser.error("Aucune annotation suffisamment fiable et cohérente à entraîner.")
    pass2_agreements = sum(r["accord_seconde_passe"] == "true" for r in rows)
    texts = [r["texte"] for r in eligible]
    labels = [r["niveau_annotation_ia"] for r in eligible]
    groups = [r["scenario"] for r in eligible]
    if set(labels) != set(LABELS):
        parser.error(f"Les exemples retenus ne couvrent pas toutes les classes: {Counter(labels)}")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, test_idx = next(cv.split(texts, labels, groups))
    train_groups = {groups[i] for i in train_idx}
    test_groups = {groups[i] for i in test_idx}
    if train_groups & test_groups:
        raise RuntimeError("Fuite de scénario entre entraînement et test.")

    eval_model = make_model().fit([texts[i] for i in train_idx], [labels[i] for i in train_idx])
    expected = [labels[i] for i in test_idx]
    predictions = eval_model.predict([texts[i] for i in test_idx])
    probabilities = eval_model.predict_proba([texts[i] for i in test_idx])
    confidence = probabilities.max(axis=1)
    p, r, f, support = precision_recall_fscore_support(
        expected, predictions, labels=LABELS, zero_division=0,
    )
    per_class = {label: {"precision": float(p[i]), "recall": float(r[i]),
                         "f1": float(f[i]), "support": int(support[i])}
                 for i, label in enumerate(LABELS)}
    thresholds = {}
    for threshold in (.25, .30, .35, .40, .45, .50, .60):
        accepted = [i for i, score in enumerate(confidence) if score >= threshold]
        thresholds[str(threshold)] = {
            "coverage": len(accepted) / len(test_idx),
            "accuracy_when_accepted": accuracy_score(
                [expected[i] for i in accepted], [predictions[i] for i in accepted]
            ) if accepted else None,
        }

    # Refit the deployable experimental candidate on all eligible rows only
    # after recording the untouched grouped test metrics above.
    final_model = make_model().fit(texts, labels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": final_model, "labels": LABELS,
                 "confidence_threshold": .40,
                 "artifact_type": "prototype_ai_annotated_synthetic"}, args.out)
    metrics = {
        "rubric": "docs/grille_annotation_scolaire.md",
        "annotation_source": "annotation_ia; aucune validation humaine",
        "rows_total": len(rows),
        "second_pass_agreements": pass2_agreements,
        "second_pass_disagreements": len(rows) - pass2_agreements,
        "second_pass_agreement_rate": pass2_agreements / len(rows),
        "rows_excluded_as_ambiguous_or_low_confidence": len(rows) - len(eligible),
        "rows_used": len(eligible),
        "class_distribution_train": dict(Counter(labels[i] for i in train_idx)),
        "class_distribution_test": dict(Counter(expected)),
        "scenario_groups_train": len(train_groups),
        "scenario_groups_test": len(test_groups),
        "scenario_overlap": len(train_groups & test_groups),
        "test_rows": len(test_idx),
        "accuracy": accuracy_score(expected, predictions),
        "precision_macro": float(np.mean(p)),
        "recall_macro": float(np.mean(r)),
        "f1_macro": float(np.mean(f)),
        "f1_weighted": float(np.average(f, weights=support)),
        "per_class": per_class,
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(expected, predictions, labels=LABELS).tolist(),
        "classification_report": classification_report(
            expected, predictions, labels=LABELS, output_dict=True, zero_division=0,
        ),
        "selective_prediction": thresholds,
        "deployment_threshold": .40,
        "model_path": str(args.out),
        "warning": "Test sur données synthétiques et étiquettes IA; ne prouve pas la performance réelle.",
    }
    metrics_path = args.out.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Prototype: {args.out}")
    print(f"Métriques: {metrics_path}")


if __name__ == "__main__":
    main()
