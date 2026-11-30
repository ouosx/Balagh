"""Essai manuel du modèle de sentiment original."""
from nlp.nlp_service import classify_report_fr, ModelUnavailableError


def main():
    reports = [
        "L'étudiant est arrivé en retard mais a respecté les consignes.",
        "L'étudiant a insulté le professeur et perturbé le cours.",
        "Une agression physique a eu lieu entre deux étudiants.",
        "Aucun incident n'a été constaté.",
    ]
    try:
        for report in reports:
            print(classify_report_fr(report))
    except ModelUnavailableError as exc:
        print(exc)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
