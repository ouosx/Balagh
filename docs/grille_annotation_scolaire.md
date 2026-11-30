# Grille d'annotation IA provisoire — incidents scolaires

Cette grille est un prototype de triage de signalements, pas un règlement
disciplinaire. Elle ne détermine ni la culpabilité ni une sanction. Une personne
responsable doit examiner chaque situation; les annotations IA restent
provisoires.

## Niveaux

- `mineur`: fait isolé, faible impact, sans atteinte ni risque immédiat (retard
  ponctuel, oubli, bavardage limité).
- `modere`: comportement non violent répété ou atteinte limitée (insultes,
  perturbation répétée, dégradation mineure, prise d'un objet rapportée). Ne pas
  déduire l'identité de l'auteur si le texte ne l'établit pas.
- `grave`: violence physique avec blessure rapportée ou harcèlement persistant
  avec conséquence sérieuse explicitement rapportée. Décrire la gravité du fait,
  jamais la responsabilité ni la sanction.
- `a_verifier`: menace ou risque dont la nature, l'imminence ou les faits restent
  à établir; risque médical/de protection/matériel sans acte disciplinaire établi;
  contexte contradictoire ou confiance insuffisante. C'est une abstention et un
  aiguillage vers un adulte/protocole, pas un niveau disciplinaire.
- `hors_incident`: demande administrative, remerciement, hypothèse ou signalement
  dont l'absence d'incident est confirmée.

## Axes examinés

1. Urgence et possibilité de dommage immédiat: consignées séparément dans
   `urgence_triage_ia`. Une urgence immédiate peut accompagner une classe `grave`
   (par exemple une blessure déjà rapportée); elle ne transforme pas à elle seule
   la gravité en `a_verifier`.
2. Conséquence décrite (blessure, interruption, perte ou dommage matériel).
3. Répétition et durée (un fait isolé ne devient pas grave par un mot intense).
4. Nature et contexte (intention rapportée, négation, fait confirmé ou allégué,
   informations manquantes).
5. Incertitude d'attribution ou de contexte (abstention plutôt que supposition).

La seconde passe est un contrôle de cohérence codé séparément à partir de cette
grille. Elle n'est pas une validation humaine ni un second expert indépendant.
Les divergences sont conservées et exclues de l'entraînement par défaut.

## Provenance et limites

Chaque ligne reçoit `annotation_source=annotation_ia`. Les textes créés ici
portent `origine=fictif`; les textes de l'entrée sont également tous déclarés
fictifs. Les colonnes `niveau_valide` et `validation_humaine` restent vides. Les
scores de confiance décrivent la confiance de l'annotation provisoire, pas une
probabilité que le récit soit vrai. Les performances sur ces données ne mesurent
pas la performance sur de vrais établissements.

Les lignes source conservent aussi les deux suggestions d'IA et les remarques de
désaccord présentes dans le fichier fourni, pour rendre la comparaison auditable.
Les cas signalés ambigus ou divergents sont écartés de l'entraînement provisoire.
