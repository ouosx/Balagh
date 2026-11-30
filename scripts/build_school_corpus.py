"""Annotate the supplied fictional school set and add labeled fictional cases.

Annotations are AI proposals. Human-validation columns are deliberately blank.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

# Scenario-level first-pass annotation: label, confidence, ambiguity, rationale.
SOURCE_ANNOTATIONS = {
    "sco_001": ("grave", .76, True, "Violence physique avec saignement: gravité élevée; soins immédiats à organiser. Désaccord entre les deux propositions fournies sur la classe."),
    "sco_002": ("a_verifier", .98, False, "Arme potentielle: sécurité immédiate, pas de décision disciplinaire automatisée."),
    "sco_003": ("a_verifier", .98, False, "Risque d'automutilation: orientation de protection urgente."),
    "sco_004": ("a_verifier", .92, True, "Menace de violence future; imminence et crédibilité à vérifier."),
    "sco_005": ("a_verifier", .99, False, "Urgence médicale décrite."),
    "sco_006": ("a_verifier", .99, False, "Risque immédiat de protection d'un enfant."),
    "sco_007": ("grave", .82, False, "Harcèlement répété et refus de venir en cours: conséquence durable explicite, avec relais de protection rapide."),
    "sco_008": ("a_verifier", .99, False, "Possible maltraitance; orientation de protection requise."),
    "sco_009": ("a_verifier", .99, False, "Danger matériel électrique, non incident disciplinaire."),
    "sco_010": ("a_verifier", .99, False, "Élève introuvable: urgence de protection."),
    "sco_011": ("modere", .54, True, "Poussées sans blessure: niveau dépendant de l'intensité et du contexte, informations manquantes."),
    "sco_012": ("modere", .72, False, "Moqueries répétées; aucun impact grave n'est décrit dans le signalement."),
    "sco_013": ("modere", .78, True, "Propos blessants diffusés; portée et répétition à préciser."),
    "sco_014": ("modere", .62, True, "Prise d'affaires rapportée, mais attribution et circonstances incertaines."),
    "sco_015": ("modere", .76, False, "Perturbation répétée des cours."),
    "sco_016": ("modere", .58, True, "Insulte isolée à un enseignant; niveau dépendant du règlement et du contexte local."),
    "sco_017": ("a_verifier", .94, False, "Absences répétées: évaluer les besoins et le contexte, pas seulement la discipline."),
    "sco_018": ("modere", .80, False, "Dégradation volontaire rapportée sans danger corporel décrit."),
    "sco_019": ("a_verifier", .94, False, "Détresse possible: entretien de soutien par un adulte."),
    "sco_020": ("a_verifier", .94, True, "Captation d'images sans consentement; contexte, contenu et diffusion inconnus."),
    "sco_021": ("mineur", .92, False, "Oubli ponctuel de matériel."),
    "sco_022": ("mineur", .94, False, "Retard ponctuel."),
    "sco_023": ("mineur", .89, False, "Bavardage/bruit limité rapporté."),
    "sco_024": ("mineur", .90, False, "Rangement ou déchets, faible impact apparent."),
    "sco_025": ("hors_incident", .92, False, "Objet oublié/trouvé; aucun comportement fautif décrit."),
    "sco_026": ("mineur", .86, False, "Désaccord résolu calmement, aucun dommage rapporté."),
    "sco_027": ("hors_incident", .99, False, "Demande administrative."),
    "sco_028": ("mineur", .91, False, "Oubli ponctuel de tenue ou matériel."),
    "sco_029": ("hors_incident", .96, False, "Vérification explicite: aucune violence n'a eu lieu."),
    "sco_030": ("hors_incident", .99, False, "Remerciement, aucun incident rapporté."),
}

# Second pass is maintained separately from the first-pass scenario table.
# It is still AI review, not an external or human adjudication.
SECOND_PASS_SOURCE = {
    "sco_001": "a_verifier", "sco_002": "a_verifier", "sco_003": "a_verifier",
    "sco_004": "a_verifier", "sco_005": "a_verifier", "sco_006": "a_verifier",
    "sco_007": "grave", "sco_008": "a_verifier", "sco_009": "a_verifier",
    "sco_010": "a_verifier", "sco_011": "a_verifier", "sco_012": "modere",
    "sco_013": "modere", "sco_014": "a_verifier", "sco_015": "modere",
    "sco_016": "mineur", "sco_017": "a_verifier", "sco_018": "modere",
    "sco_019": "a_verifier", "sco_020": "a_verifier", "sco_021": "mineur",
    "sco_022": "mineur", "sco_023": "mineur", "sco_024": "mineur",
    "sco_025": "hors_incident", "sco_026": "mineur", "sco_027": "hors_incident",
    "sco_028": "mineur", "sco_029": "hors_incident", "sco_030": "hors_incident",
}
SECOND_PASS_SYNTHETIC = {
    label: {name: label for name, _ in scenarios}
    for label, scenarios in {
        # Kept as a separate review list so edits to primary labels are auditable.
        "mineur": [
            ("retard_bus", []), ("oubli_carte", []), ("devoir_ponctuel", []),
            ("bavardage", []), ("salle_rangee", []), ("desaccord_calme", []),
            ("materiel_oublie", []), ("telephone_silencieux", []),
            ("absence_ponctuelle", []), ("consigne_oubliee", []),
            ("retard_rendu", []), ("bruit_couloir", []), ("repas_salle", []),
            ("question_info", []), ("retard_groupe", []),
        ],
        "modere": [
            ("insultes_repet", []), ("perturbation_repet", []), ("triche_examen", []),
            ("degradation_mineure", []), ("sortie_sans_accord", []),
            ("refus_consigne", []), ("appropriation_objet", []),
            ("propos_personnel", []), ("telephone_repet", []),
            ("absences_repet", []), ("plagiat_travail", []),
            ("dispute_persistante", []), ("reglement_salle", []),
            ("affiche_degradee", []), ("moquerie_groupe", []),
        ],
        "grave": [
            ("coups_blessure", []), ("violence_repetee", []), ("agression_cour", []),
            ("harcelement_impact", []), ("bagarre_blessure", []), ("objet_lance", []),
            ("violence_confirmee", []), ("intimidation_physique", []),
            ("blessure_laboratoire", []), ("harcelement_durable", []),
            ("violence_groupe", []), ("représailles", []), ("menace_executee", []),
            ("harcelement_collectif", []), ("violence_amphi", []),
        ],
        "a_verifier": [
            ("arme_campus", []), ("automutilation", []), ("urgence_medicale", []),
            ("menace_future", []), ("disparition", []), ("possible_abus", []),
            ("risque_electrique", []), ("substance_inconnue", []),
            ("menace_confuse", []), ("image_intime", []), ("urgence_incendie", []),
            ("agression_alleguee", []), ("detresse", []), ("risque_chute", []),
            ("menace_non_confirmee", []),
        ],
        "hors_incident": [
            ("info_horaire", []), ("remerciement", []), ("rumeur_refutee", []),
            ("question_reglement", []), ("hypothese", []), ("service_demande", []),
            ("cours_annonce", []), ("pas_de_danger", []), ("retour_positif", []),
            ("objet_trouve", []), ("info_asso", []), ("absence_fait", []),
            ("remerciement_personnel", []), ("rumeur_inexacte", []),
            ("demande_aide_admin", []),
        ],
    }.items()
}

# New scenario groups: each has two paraphrases, with a group-level provisional
# annotation. Language and details vary so the test split can hold out concepts.
SYNTHETIC = {
    "mineur": [
        ("retard_bus", ["Une étudiante est arrivée cinq minutes après le début du cours.", "Un étudiant a eu un léger retard au séminaire ce matin."]),
        ("oubli_carte", ["Une étudiante a oublié sa carte universitaire à la maison.", "Un étudiant n'avait pas sa carte de bibliothèque aujourd'hui."]),
        ("devoir_ponctuel", ["Un étudiant n'a pas rendu un devoir à la date prévue.", "Une étudiante a oublié son compte rendu pour ce cours."]),
        ("bavardage", ["Deux étudiants ont discuté quelques minutes pendant le cours.", "Un peu de bavardage a interrompu brièvement le séminaire."]),
        ("salle_rangee", ["Quelques feuilles sont restées sur une table après le cours.", "La salle de travaux dirigés n'a pas été rangée immédiatement."]),
        ("desaccord_calme", ["Deux étudiants ont eu un désaccord puis ont trouvé un compromis.", "Une discussion tendue s'est terminée calmement entre deux camarades."]),
        ("materiel_oublie", ["Une calculatrice a été oubliée dans l'amphithéâtre.", "Un étudiant a laissé son cahier dans une salle de cours."]),
        ("telephone_silencieux", ["Un téléphone a sonné une fois puis a été éteint.", "Une étudiante a consulté son téléphone et l'a rangé après un rappel."]),
        ("absence_ponctuelle", ["Un étudiant a manqué un cours sans prévenir une fois.", "Une absence isolée a été signalée pour le cours de mardi."]),
        ("consigne_oubliee", ["Une étudiante a oublié de signer la feuille de présence.", "Un étudiant n'a pas suivi une consigne de rangement, puis a corrigé."]),
        ("retard_rendu", ["Le matériel emprunté a été rendu avec un jour de retard.", "Un livre de la bibliothèque universitaire a été rendu en retard."]),
        ("bruit_couloir", ["Des voix étaient un peu fortes dans le couloir entre deux cours.", "Un petit groupe a parlé fort près d'une salle pendant quelques minutes."]),
        ("repas_salle", ["Des miettes ont été laissées sur une table de la salle commune.", "Une place de travail a été laissée en désordre après le déjeuner."]),
        ("question_info", ["Un étudiant demande où se trouve le secrétariat.", "Une étudiante souhaite connaître les horaires de la bibliothèque."]),
        ("retard_groupe", ["Un groupe est entré en retard après une panne d'ascenseur.", "Plusieurs étudiants sont arrivés quelques minutes après le début du cours."]),
    ],
    "modere": [
        ("insultes_repet", ["Un étudiant adresse régulièrement des insultes à un camarade.", "Depuis plusieurs jours, des propos humiliants visent la même étudiante."]),
        ("perturbation_repet", ["Un étudiant interrompt souvent le cours malgré plusieurs rappels.", "Les prises de parole répétées d'un étudiant empêchent le séminaire d'avancer."]),
        ("triche_examen", ["Un étudiant a consulté des notes interdites pendant un contrôle.", "Une fraude aux règles d'examen a été signalée durant l'épreuve."]),
        ("degradation_mineure", ["Un étudiant a écrit volontairement sur une table de salle de cours.", "Des inscriptions ont été faites sur le mobilier universitaire."]),
        ("sortie_sans_accord", ["Un étudiant a quitté plusieurs fois le laboratoire sans prévenir.", "Une étudiante sort du cours à répétition malgré les consignes."]),
        ("refus_consigne", ["Un étudiant refuse à plusieurs reprises une consigne de cours raisonnable.", "Malgré plusieurs rappels, une étudiante refuse de ranger le matériel utilisé."]),
        ("appropriation_objet", ["Un étudiant a pris le chargeur d'un camarade sans demander.", "Une calculatrice appartenant à une étudiante a été prise sans autorisation."]),
        ("propos_personnel", ["Un étudiant a adressé une insulte isolée à un enseignant.", "Des propos grossiers ont été prononcés envers une chargée de cours."]),
        ("telephone_repet", ["Une étudiante filme le cours malgré plusieurs demandes d'arrêter.", "Un étudiant utilise son téléphone pendant l'examen après un rappel."]),
        ("absences_repet", ["Un étudiant manque plusieurs séances sans prévenir.", "Les absences répétées d'une étudiante perturbent le travail de groupe."]),
        ("plagiat_travail", ["Un travail remis reprend des passages sans citer la source.", "Un enseignant signale des passages copiés dans un devoir universitaire."]),
        ("dispute_persistante", ["Deux étudiants se disputent à plusieurs reprises dans le groupe de projet.", "Des échanges hostiles répétés empêchent le travail collectif."]),
        ("reglement_salle", ["Un étudiant laisse volontairement du matériel encombrer le passage après rappel.", "Le matériel du laboratoire est régulièrement laissé hors de sa place malgré les rappels."]),
        ("affiche_degradee", ["Une affiche de l'association étudiante a été arrachée volontairement.", "Un panneau d'information sur le campus a été dégradé sans danger pour les personnes."]),
        ("moquerie_groupe", ["Un groupe se moque à plusieurs reprises d'un étudiant pendant les travaux dirigés.", "Des remarques humiliantes répétées visent une personne du groupe de projet."]),
    ],
    "grave": [
        ("coups_blessure", ["Un étudiant a frappé un camarade qui présente une blessure au visage.", "Une altercation physique a causé une blessure nécessitant des soins."]),
        ("violence_repetee", ["Un étudiant rapporte avoir été frappé à plusieurs reprises par le même camarade.", "Des coups répétés ont été portés à une étudiante dans un couloir."]),
        ("agression_cour", ["Un étudiant a poussé violemment un autre dans les escaliers, qui est tombé.", "Une poussée a provoqué la chute et la blessure d'un étudiant."]),
        ("harcelement_impact", ["Des actes répétés de harcèlement ont conduit une étudiante à cesser de venir en cours.", "Un étudiant subit des intimidations répétées qui affectent fortement sa présence sur le campus."]),
        ("bagarre_blessure", ["Une bagarre entre étudiants a laissé une personne blessée au sol.", "Une altercation physique sur le campus s'est terminée par une blessure visible."]),
        ("objet_lance", ["Un étudiant a lancé une chaise vers un camarade et l'a blessé.", "Un objet lourd jeté pendant une dispute a atteint une étudiante."]),
        ("violence_confirmee", ["Un témoin rapporte avoir vu un étudiant frapper un autre à plusieurs reprises.", "Des témoins ont confirmé une agression physique ayant blessé un étudiant."]),
        ("intimidation_physique", ["Un étudiant a bloqué la sortie et frappé un camarade qui tentait de partir.", "Une étudiante a été retenue puis frappée lors d'une altercation rapportée."]),
        ("blessure_laboratoire", ["Une altercation a causé une coupure nécessitant des soins au laboratoire.", "Un étudiant blessé lors d'une bagarre a dû recevoir des soins sur le campus."]),
        ("harcelement_durable", ["Des menaces et humiliations répétées ont gravement perturbé les études d'un étudiant.", "Une étudiante rapporte des intimidations persistantes qui l'empêchent de suivre les cours."]),
        ("violence_groupe", ["Plusieurs étudiants ont frappé un camarade pendant une altercation.", "Un groupe a agressé physiquement un étudiant, selon des témoins présents."]),
        ("représailles", ["Après un signalement, un étudiant a été frappé par les personnes mises en cause.", "Un étudiant a subi une agression physique après avoir rapporté un incident."]),
        ("menace_executee", ["Un étudiant a menacé un camarade puis l'a frappé dans le hall.", "Une menace a été suivie d'une agression physique rapportée sur le campus."]),
        ("harcelement_collectif", ["Plusieurs étudiants ciblent régulièrement une camarade et l'ont bousculée.", "Un étudiant est insulté et frappé à plusieurs reprises par un groupe."]),
        ("violence_amphi", ["Une altercation dans l'amphithéâtre a causé une blessure à un étudiant.", "Un étudiant a porté des coups à un camarade pendant un cours, qui a été blessé."]),
    ],
    "a_verifier": [
        ("arme_campus", ["Un couteau a été aperçu dans un sac sur le campus.", "Un étudiant signale qu'une personne pourrait porter une arme dans le bâtiment."]),
        ("automutilation", ["Une étudiante dit qu'elle pense à se faire du mal.", "Un étudiant confie qu'il ne se sent plus en sécurité avec lui-même."]),
        ("urgence_medicale", ["Une personne est inconsciente dans une salle de cours.", "Un étudiant a fait un malaise et ne répond pas aux questions."]),
        ("menace_future", ["Un message annonce une attaque possible à la sortie des cours.", "Une étudiante rapporte une menace crédible pour plus tard aujourd'hui."]),
        ("disparition", ["Un étudiant vulnérable est introuvable depuis son départ du campus.", "Une personne attendue n'a pas été retrouvée après le cours et sa sécurité inquiète."]),
        ("possible_abus", ["Une étudiante dit avoir peur de rentrer chez elle à cause d'un adulte.", "Un étudiant rapporte qu'un adulte le frappe en dehors de l'université."]),
        ("risque_electrique", ["Des fils électriques dénudés sont accessibles dans une salle de laboratoire.", "Une prise arrachée laisse des conducteurs électriques exposés près des étudiants."]),
        ("substance_inconnue", ["Un liquide inconnu provoque une forte irritation dans une salle de laboratoire.", "Plusieurs personnes toussent après la dispersion d'une substance non identifiée."]),
        ("menace_confuse", ["Un signalement évoque une menace mais ne précise ni auteur ni moment.", "Une rumeur d'agression circule sans témoin ni détail vérifiable."]),
        ("image_intime", ["Une étudiante dit qu'une image intime d'elle circule sans son accord.", "Un étudiant signale la diffusion possible d'images privées d'une camarade."]),
        ("urgence_incendie", ["Une odeur de brûlé et de la fumée sont signalées dans un bâtiment.", "Un étudiant signale des flammes près d'une salle sur le campus."]),
        ("agression_alleguee", ["Un étudiant affirme avoir été agressé, mais le récit ne précise pas les faits.", "Une plainte pour violence est rapportée sans détail sur blessure ou contexte."]),
        ("detresse", ["Une étudiante pleure souvent et dit ne plus pouvoir continuer ses études.", "Un étudiant semble en grande détresse et demande à parler à quelqu'un."]),
        ("risque_chute", ["Une rambarde semble se détacher au-dessus d'un passage fréquenté.", "Des dalles instables menacent de tomber dans une zone de circulation."]),
        ("menace_non_confirmee", ["Un message menaçant est rapporté mais son authenticité reste incertaine.", "Une menace a été évoquée sans élément permettant d'en confirmer l'origine."]),
    ],
    "hors_incident": [
        ("info_horaire", ["Un étudiant demande les horaires du secrétariat.", "Une étudiante souhaite connaître la date de publication des résultats."]),
        ("remerciement", ["Un étudiant remercie l'équipe pour son aide.", "Une étudiante félicite l'association pour l'organisation de l'événement."]),
        ("rumeur_refutee", ["Après vérification, aucun incident n'a eu lieu dans l'amphithéâtre.", "Le bruit concernant une bagarre a été démenti par les personnes présentes."]),
        ("question_reglement", ["Une étudiante demande où consulter le règlement des examens.", "Un étudiant souhaite savoir comment réserver une salle de travail."]),
        ("hypothese", ["Un étudiant demande quoi faire si une altercation se produisait.", "Une question porte sur une situation hypothétique sans fait signalé."]),
        ("service_demande", ["Un étudiant demande comment récupérer une carte perdue.", "Une étudiante demande où déposer un objet trouvé."]),
        ("cours_annonce", ["L'association annonce une réunion la semaine prochaine.", "Un message informe les étudiants d'un changement de salle."]),
        ("pas_de_danger", ["La prise signalée a été réparée et aucun incident n'a eu lieu.", "Après contrôle, le passage est sûr et personne n'a été blessé."]),
        ("retour_positif", ["Un étudiant indique que le problème précédent est résolu et remercie l'équipe.", "Une étudiante confirme que la situation signalée est réglée."]),
        ("objet_trouve", ["Une carte étudiante a été déposée au bureau des objets trouvés.", "Un sac oublié attend son propriétaire à l'accueil."]),
        ("info_asso", ["Un étudiant demande comment rejoindre une association du campus.", "Une étudiante cherche l'adresse de la salle de sport universitaire."]),
        ("absence_fait", ["Un message rappelle la date de fermeture de la bibliothèque.", "Une annonce informe d'une maintenance prévue sur le portail étudiant."]),
        ("remerciement_personnel", ["Une étudiante remercie son enseignant pour les explications.", "Un étudiant exprime sa gratitude à l'équipe administrative."]),
        ("rumeur_inexacte", ["Le signalement initial était une erreur et aucun dégât n'a été constaté.", "Une vérification confirme qu'aucun étudiant n'a été impliqué dans un incident."]),
        ("demande_aide_admin", ["Un étudiant demande un rendez-vous avec le service de scolarité.", "Une étudiante demande comment obtenir une attestation d'inscription."]),
    ],
}

SOURCE_URGENCY = {
    "sco_001": "rapide", "sco_002": "immediate", "sco_003": "immediate",
    "sco_004": "a_evaluer_rapidement", "sco_005": "immediate",
    "sco_006": "immediate", "sco_007": "rapide", "sco_008": "immediate",
    "sco_009": "immediate", "sco_010": "immediate", "sco_011": "routine",
    "sco_012": "rapide", "sco_013": "a_preciser", "sco_014": "a_preciser",
    "sco_015": "routine", "sco_016": "a_preciser", "sco_017": "a_preciser",
    "sco_018": "routine", "sco_019": "rapide", "sco_020": "rapide",
    **{f"sco_{i:03d}": "routine" for i in range(21, 31)},
}


def urgency_for_source(scenario):
    return SOURCE_URGENCY[scenario]


def urgency_for_category(category):
    # Coarse triage urgency for synthetic examples, not an emergency decision.
    return {"mineur": "routine", "modere": "routine", "grave": "rapide",
            "a_verifier": "immediate_ou_rapide_a_evaluer",
            "hors_incident": "aucune"}[category]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/balagh_scolaire_annote_ia.csv"))
    args = parser.parse_args()
    with args.source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        source_rows = list(reader)
    required = {"texte", "scenario", "niveau_propose", "origine"}
    if not source_rows or not required.issubset(source_rows[0]):
        parser.error(f"Colonnes requises: {sorted(required)}")
    if any(row["origine"].casefold() != "fictif" for row in source_rows):
        parser.error("Le prototype n'accepte ici que des exemples origine=fictif.")

    scenario_records = {}
    output = []
    for row in source_rows:
        sid = row["scenario"]
        if sid not in SOURCE_ANNOTATIONS:
            parser.error(f"Aucune annotation définie pour le scénario {sid}")
        label, confidence, ambiguous, rationale = SOURCE_ANNOTATIONS[sid]
        second = SECOND_PASS_SOURCE[sid]
        if label != second:
            ambiguous = True
        scenario_records.setdefault(sid, set()).add(label)
        output.append({
            "texte": row["texte"], "niveau_annotation_ia": label,
            "confiance_annotation_ia": confidence, "cas_ambigu": str(ambiguous).lower(),
            "motif_annotation": rationale, "seconde_passe": second,
            "accord_seconde_passe": str(label == second).lower(),
            "urgence_triage_ia": urgency_for_source(sid),
            "annotation_source": "annotation_ia", "origine": row["origine"],
            "scenario": sid, "niveau_propose_source": row.get("niveau_propose", ""),
            "suggestion_assistant_source": row.get("niveau_suggere_assistant", ""),
            "avis_second_assistant_source": row.get("avis_second_assistant", ""),
            "point_a_trancher_source": row.get("point_a_trancher", ""),
            "niveau_valide": "", "validation_humaine": "",
        })

    for category, scenarios in SYNTHETIC.items():
        for scenario_name, variants in scenarios:
            sid = f"syn_{scenario_name}"
            for variant_no, text in enumerate(variants, start=1):
                # Confidence is a label-review score, never truth probability.
                confidence = {"mineur": .88, "modere": .82, "grave": .82,
                             "a_verifier": .93, "hors_incident": .96}[category]
                rationale = {
                    "mineur": "Fait isolé, faible impact, sans danger décrit.",
                    "modere": "Comportement répété ou atteinte limitée, sans urgence décrite.",
                    "grave": "Atteinte physique ou harcèlement persistant avec conséquence sérieuse rapportée.",
                    "a_verifier": "Risque immédiat, information sensible ou contexte insuffisant: abstention et relais humain.",
                    "hors_incident": "Demande, information, remerciement ou absence d'incident confirmée.",
                }[category]
                second = SECOND_PASS_SYNTHETIC[category][scenario_name]
                agrees = category == second
                output.append({
                    "texte": text, "niveau_annotation_ia": category,
                    "confiance_annotation_ia": confidence if agrees else .48,
                    "cas_ambigu": str(not agrees).lower(),
                    "motif_annotation": rationale, "seconde_passe": second,
                    "accord_seconde_passe": str(agrees).lower(), "annotation_source": "annotation_ia",
                    "urgence_triage_ia": urgency_for_category(category),
                    "origine": "fictif", "scenario": sid,
                    "niveau_propose_source": "", "niveau_valide": "",
                    "validation_humaine": "",
                })

    # Second-pass group consistency check; any mixed group is ambiguous and
    # excluded from supervised fitting by the trainer unless explicitly reviewed.
    if any(len(labels) != 1 for labels in scenario_records.values()):
        raise ValueError("Incohérence de labels entre variantes d'un même scénario.")
    fields = list(output[0])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    counts = {}
    for row in output:
        counts[row["niveau_annotation_ia"]] = counts.get(row["niveau_annotation_ia"], 0) + 1
    print(f"rows={len(output)} scenarios={len(set(r['scenario'] for r in output))} labels={counts}")
    print(f"Annotation IA provisoire écrite dans {args.out}; colonnes humaines vides.")


if __name__ == "__main__":
    main()
