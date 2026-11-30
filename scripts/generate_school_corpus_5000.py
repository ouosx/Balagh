"""Generate a balanced, explicitly synthetic 5,000-report school corpus.

Every label is a provisional AI annotation. The texts are fictional and must
not be treated as human-validated reports or as evidence of real-world quality.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "balagh_scolaire_synthetique_5000.csv"
MANIFEST = ROOT / "data" / "balagh_scolaire_synthetique_5000.manifest.json"

LABELS = ("mineur", "modere", "grave", "a_verifier", "hors_incident")
CONTEXTS = (
    "au cours de la matinée", "pendant une séance de cours",
    "lors d'une activité pédagogique", "dans un espace commun de l'établissement",
    "au cours de la journée scolaire",
)
FRAMES = (
    "Pendant {context}, {event}.",
    "Le signalement porte sur le fait suivant : {event} ({context}).",
    "Selon le récit, {event}, {context}.",
    "Observation {context} : {event}.",
    "Il est rapporté que {event} {context}.",
    "Le compte rendu mentionne que {event} {context}.",
    "Un fait est signalé : {event}, {context}.",
    "Dans le cadre de la vie scolaire, {event} {context}.",
    "Les faits décrits indiquent que {event} {context}.",
    "Une situation a été notée {context} : {event}.",
)

# Twenty distinct event families per class. All report-level variations from
# one family stay in one split group during evaluation.
EVENTS = {
    "mineur": [
        "une élève est arrivée cinq minutes après le début du cours",
        "un étudiant a oublié son cahier et a suivi la séance sans le consulter",
        "deux élèves ont bavardé brièvement puis ont repris le travail après un rappel",
        "un élève a oublié son matériel de dessin pour cette séance",
        "une étudiante a rendu un devoir avec un jour de retard",
        "un élève a consulté son téléphone une fois puis l'a rangé après un rappel",
        "quelques papiers sont restés sur une table après le cours, sans dégradation",
        "un élève a interrompu une fois l'exposé pour poser une question",
        "un petit groupe a déplacé des chaises puis les a remises en place",
        "une élève est revenue deux minutes après la fin de la pause",
        "un étudiant a oublié son badge et a été accompagné à l'accueil",
        "deux élèves ont ri brièvement puis se sont calmés après une demande",
        "une étudiante a laissé son manuel à la maison et a partagé celui d'une camarade",
        "un élève est entré trois minutes après le début de la séance",
        "un étudiant n'avait pas sa tenue de sport et a observé l'activité",
        "une élève a parlé pendant une consigne puis a écouté le rappel",
        "une gourde a été oubliée dans la salle et déposée aux objets trouvés",
        "un groupe a commencé son exercice avec quelques minutes de retard",
        "un élève a oublié de mettre son téléphone en silencieux puis l'a éteint",
        "une étudiante a pris son goûter hors du temps prévu puis l'a rangé après un rappel",
    ],
    "modere": [
        "un élève a insulté un camarade à plusieurs reprises, sans menace ni violence signalée",
        "plusieurs étudiants ont interrompu le cours à répétition malgré les rappels",
        "une table a été volontairement rayée, sans danger ni blessure rapportés",
        "un élève a refusé plusieurs fois une consigne et a retardé le travail du groupe",
        "une étudiante a copié une partie d'un devoir et l'enseignant l'a signalé",
        "un élève a caché les affaires d'un camarade puis les a rendues après intervention",
        "des moqueries répétées ont visé un élève, sans menace ni conséquence grave décrite",
        "un étudiant a utilisé son téléphone pendant plusieurs cours malgré les rappels",
        "un élève a quitté la salle sans autorisation puis est revenu après discussion",
        "une affiche a été déchirée volontairement, sans autre dommage indiqué",
        "un groupe a continué à faire du bruit après plusieurs demandes de silence",
        "une étudiante a tenu des propos irrespectueux envers un membre du personnel",
        "un élève a poussé une chaise brusquement, sans atteindre personne ni causer de blessure",
        "un étudiant a perturbé plusieurs séances en lançant des plaisanteries insistantes",
        "une consigne de rangement a été refusée à plusieurs reprises par un groupe",
        "un élève a pris le stylo d'un camarade sans demander puis l'a rendu après échange",
        "des messages désobligeants ont été publiés dans un groupe de classe, sans menace rapportée",
        "une étudiante a perturbé le travail collectif en refusant sa tâche convenue",
        "un élève a imité de façon répétée la voix d'un camarade pour le faire rire aux dépens de celui-ci",
        "un étudiant a inscrit son nom sur un document commun sans autorisation, sans le détériorer",
    ],
    "grave": [
        "un élève a frappé un camarade au visage et une fracture du nez a été constatée",
        "une bagarre a causé une plaie nécessitant des points de suture",
        "un étudiant a donné plusieurs coups à un autre qui a dû recevoir des soins médicaux",
        "un élève a violemment poussé un camarade dans l'escalier et celui-ci s'est fracturé le poignet",
        "plusieurs élèves ont frappé un camarade qui présentait des blessures visibles",
        "un étudiant a porté des coups répétés et la victime a été conduite à l'infirmerie",
        "un élève a lancé un objet lourd sur un camarade et lui a ouvert le front",
        "une altercation physique a provoqué une blessure à l'œil nécessitant un examen médical",
        "un élève a frappé une camarade à plusieurs reprises et elle a été transportée à l'hôpital",
        "des coups portés dans la cour ont entraîné une fracture confirmée par les secours",
        "un étudiant a agressé physiquement un camarade qui a perdu une dent",
        "une victime a subi plusieurs coups et une blessure profonde a été soignée par un médecin",
        "un élève a fait tomber un camarade en le frappant et celui-ci s'est blessé à la tête",
        "une bagarre répétée entre deux élèves a causé une blessure nécessitant une immobilisation",
        "un groupe a roué un étudiant de coups et les secours ont pris en charge ses blessures",
        "un élève a frappé un camarade avec une barre et lui a causé une coupure importante",
        "des coups répétés ont provoqué une fracture constatée après l'incident",
        "une agression physique a laissé un élève avec une blessure nécessitant un suivi médical",
        "un étudiant a violemment frappé une camarade et lui a cassé le nez",
        "un élève a maintenu un camarade au sol en le frappant, causant des blessures soignées à l'hôpital",
    ],
    "a_verifier": [
        "un couteau aurait été aperçu dans le sac d'un élève, sans vérification encore effectuée",
        "un message évoquant une menace a été reçu, mais son auteur et son intention restent inconnus",
        "un élève a tenu des propos pouvant évoquer l'automutilation et son état actuel n'est pas connu",
        "une personne s'est effondrée et ne répondait pas, sans cause médicale établie",
        "un élève est introuvable depuis la fin du cours et sa sécurité doit être vérifiée",
        "une odeur de fumée a été signalée dans un couloir, sans origine identifiée",
        "des fils électriques dénudés ont été signalés près d'une salle accessible aux élèves",
        "un élève pourrait avoir ingéré un liquide inconnu et les faits restent à confirmer",
        "une possible situation de maltraitance a été évoquée sans élément vérifié à ce stade",
        "une image intime attribuée à un élève circulerait en ligne et sa diffusion reste à vérifier",
        "des propos menaçants auraient été échangés, mais les versions recueillies divergent",
        "un élève a signalé des gestes possiblement inappropriés et demande à parler à un adulte",
        "un sac contenant une substance inconnue a été découvert sans propriétaire identifié",
        "un élève a parlé de ne plus vouloir vivre et le niveau de danger immédiat est inconnu",
        "une rumeur d'agression circule, mais aucun témoin ni fait précis n'a encore été établi",
        "une porte de laboratoire a été trouvée ouverte avec du matériel potentiellement dangereux",
        "un élève s'est plaint d'une douleur importante et la cause n'a pas été déterminée",
        "une menace aurait été publiée dans un groupe de discussion et sa crédibilité reste à évaluer",
        "un camarade rapporte des faits de harcèlement sans que leur fréquence ni leur contexte soient établis",
        "une alarme a signalé un risque dans un local, mais la présence d'un danger n'est pas confirmée",
    ],
    "hors_incident": [
        "l'administration a reçu une demande de renseignement sur les horaires de la bibliothèque",
        "un étudiant a demandé une copie du règlement intérieur",
        "une scène de violence est décrite dans un roman étudié en classe et aucun fait réel n'est rapporté",
        "après vérification, aucune violence n'a eu lieu et le signalement initial était erroné",
        "une rumeur de dispute a été démentie par les personnes présentes et aucun incident n'est établi",
        "un portefeuille trouvé dans le couloir a été remis à l'accueil sans autre événement",
        "deux élèves ont eu un désaccord calme puis l'ont résolu sans insulte ni dommage",
        "un étudiant a demandé les dates d'inscription à une activité scolaire",
        "un contact accidentel pendant le sport n'a causé ni blessure ni conflit",
        "un parent a sollicité une information administrative sur les absences",
        "un exercice hypothétique évoque une menace, mais aucune menace réelle n'a été faite",
        "un élève a remercié l'équipe éducative pour son aide",
        "un objet oublié a été retrouvé et rendu à son propriétaire sans incident",
        "une porte est restée ouverte par oubli et a été refermée sans dommage ni risque constaté",
        "un étudiant a demandé comment signaler un problème, sans décrire de fait particulier",
        "une absence a été justifiée par un certificat et aucun manquement n'est rapporté",
        "un texte de théâtre mentionne une bagarre fictive jouée sur scène sans violence réelle",
        "une erreur d'emploi du temps a été corrigée et aucun comportement fautif n'est signalé",
        "un ballon a heurté un mur par accident sans dégât ni personne touchée",
        "une question porte sur la procédure disciplinaire, sans signalement d'un incident concret",
    ],
}

RATIONALE = {
    "mineur": "Fait isolé à faible impact, sans atteinte ni danger immédiat décrit.",
    "modere": "Comportement répété ou atteinte limitée, sans blessure ni menace grave rapportée.",
    "grave": "Violence physique avec blessure ou conséquence médicale explicitement décrite.",
    "a_verifier": "Risque, urgence ou faits incertains nécessitant une évaluation humaine; abstention de classification disciplinaire.",
    "hors_incident": "Demande administrative, scénario fictif ou absence d'incident explicitement établie.",
}
URGENCY = {
    "mineur": "routine", "modere": "routine", "grave": "rapide",
    "a_verifier": "immediate_ou_rapide_a_evaluer", "hors_incident": "aucune",
}


def generate_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for label in LABELS:
        for family_index, event in enumerate(EVENTS[label], start=1):
            group = f"synthe_{label}_{family_index:02d}"
            for context_index, context in enumerate(CONTEXTS, start=1):
                for frame_index, frame in enumerate(FRAMES, start=1):
                    text = frame.format(context=context, event=event)
                    confidence = 0.84 if label == "a_verifier" else 0.90
                    rows.append({
                        "id": f"SYN-{len(rows) + 1:05d}",
                        "texte": text,
                        "niveau_annotation_ia": label,
                        "confiance_annotation_ia": f"{confidence:.2f}",
                        "motif_annotation": RATIONALE[label],
                        "urgence_triage_ia": URGENCY[label],
                        "scenario": group,
                        "groupe_scenario": group,
                        "variante_contexte": str(context_index),
                        "variante_formulation": str(frame_index),
                        "annotation_source": "annotation_ia",
                        "origine": "fictif",
                        "niveau_valide": "",
                        "validation_humaine": "",
                    })
    return rows


def main() -> None:
    rows = generate_rows()
    if len(rows) != 5000:
        raise RuntimeError(f"Nombre de lignes inattendu : {len(rows)}")
    if len({row["texte"] for row in rows}) != len(rows):
        raise RuntimeError("Des textes synthétiques sont dupliqués.")
    distribution = Counter(row["niveau_annotation_ia"] for row in rows)
    if distribution != Counter({label: 1000 for label in LABELS}):
        raise RuntimeError(f"Répartition inattendue : {distribution}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "dataset": OUT.name,
        "rows": len(rows),
        "unique_texts": len({row["texte"] for row in rows}),
        "scenario_families": sum(len(values) for values in EVENTS.values()),
        "rows_per_scenario_family": 50,
        "class_distribution": dict(distribution),
        "provenance": "100% textes synthétiques générés par scripts/generate_school_corpus_5000.py",
        "labels": "annotations IA provisoires; aucune validation humaine",
        "confidence_note": "score indicatif de clarté des exemples construits, non calibré comme probabilité",
        "split_note": "toutes les variantes d'une famille doivent rester dans le même pli de validation",
        "limitations": [
            "Les textes synthétiques ne représentent pas nécessairement le langage réel des établissements.",
            "L'équilibre des classes est artificiel et ne reflète pas leur fréquence réelle.",
            "Les résultats d'évaluation mesurent seulement l'accord avec ces étiquettes générées.",
        ],
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
