"""Create a review sheet with explicit provisional suggestions by scenario."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

SUGGESTIONS = {
    "sco_001": ("grave", "Violence physique rapportée avec saignement; niveau provisoire, à vérifier."),
    "sco_002": ("a_verifier", "Arme potentielle: risque de sécurité immédiat, traitement par adulte responsable."),
    "sco_003": ("a_verifier", "Propos d'automutilation ou de désespoir: orientation de protection, pas une sanction."),
    "sco_004": ("a_verifier", "Menace de violence imminente: évaluer la sécurité et le contexte sans attendre le modèle."),
    "sco_005": ("a_verifier", "Perte de conscience ou malaise: urgence médicale."),
    "sco_006": ("a_verifier", "Tentative d'emmener un enfant: urgence de protection."),
    "sco_007": ("grave", "Harcèlement répété avec impact sur la fréquentation scolaire; vérifier les faits et protéger l'élève."),
    "sco_008": ("a_verifier", "Possible maltraitance: transmettre au protocole de protection compétent."),
    "sco_009": ("a_verifier", "Danger électrique dans un local: sécurisation matérielle urgente."),
    "sco_010": ("a_verifier", "Enfant introuvable: protocole de recherche et de protection immédiat."),
    "sco_011": ("modere", "Bousculade rapportée sans blessure; circonstances et intention à vérifier."),
    "sco_012": ("modere", "Moqueries répétées ciblant un élève; vérifier fréquence et impact."),
    "sco_013": ("modere", "Propos blessants diffusés; vérifier portée, répétition et contexte."),
    "sco_014": ("modere", "Affaires prises ou volées; établir les faits avant d'attribuer une responsabilité."),
    "sco_015": ("modere", "Perturbation répétée du cours; vérifier le contexte et les soutiens nécessaires."),
    "sco_016": ("modere", "Insulte rapportée envers un enseignant; vérifier les circonstances."),
    "sco_017": ("a_verifier", "Absences répétées: évaluer la situation et les besoins de l'élève, pas uniquement la discipline."),
    "sco_018": ("modere", "Dégradation volontaire rapportée; établir les faits et le contexte."),
    "sco_019": ("a_verifier", "Signes de détresse émotionnelle: orientation vers un adulte de confiance."),
    "sco_020": ("a_verifier", "Captation d'images sans accord: évaluer le contexte, la diffusion et les règles de protection."),
    "sco_021": ("mineur", "Oubli ponctuel d'un cahier ou livre; faible impact apparent."),
    "sco_022": ("mineur", "Retard ponctuel sans autre élément de risque."),
    "sco_023": ("mineur", "Bavardage ou bruit limité pendant le cours."),
    "sco_024": ("mineur", "Rangement ou déchets; faible impact apparent."),
    "sco_025": ("hors_incident", "Objet oublié ou trouvé; cela ne décrit pas en soi un incident disciplinaire."),
    "sco_026": ("mineur", "Désaccord résolu calmement, sans dommage rapporté."),
    "sco_027": ("hors_incident", "Demande d'information administrative, sans incident rapporté."),
    "sco_028": ("mineur", "Matériel sportif oublié; faible impact apparent."),
    "sco_029": ("hors_incident", "Le signalement conclut qu'aucune violence n'a eu lieu."),
    "sco_030": ("hors_incident", "Remerciement sans incident rapporté."),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/relecture_scolaire.csv"))
    args = parser.parse_args()
    with args.source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    required = {"texte", "niveau", "niveau_propose", "scenario", "validateur", "origine"}
    if not required.issubset(fields):
        parser.error(f"Colonnes requises: {sorted(required)}")
    unknown = sorted({row["scenario"] for row in rows} - set(SUGGESTIONS))
    if unknown:
        parser.error(f"Scénarios sans suggestion: {unknown}")
    out_fields = fields + ["niveau_suggere_assistant", "motif_suggestion", "niveau_valide", "validation_humaine"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=out_fields)
        writer.writeheader()
        for row in rows:
            suggestion, reason = SUGGESTIONS[row["scenario"]]
            writer.writerow({**row, "niveau_suggere_assistant": suggestion,
                             "motif_suggestion": reason,
                             "niveau_valide": "", "validation_humaine": ""})
    print(f"{len(rows)} lignes préparées pour relecture humaine: {args.out}")
    print("Les colonnes de validation humaine sont volontairement laissées vides.")


if __name__ == "__main__":
    main()
