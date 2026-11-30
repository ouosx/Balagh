# Grille provisoire de relecture scolaire

Cette grille sert à préparer une discussion et des étiquettes pour un éventuel
outil d'aide. Elle ne détermine ni culpabilité, ni sanction, ni décision
concernant un élève. Les suggestions du fichier de relecture sont rédigées par
un assistant et ne sont pas des validations humaines.

## Catégories proposées

- `mineur` : fait isolé, non violent, à faible impact, sans risque immédiat
  apparent (ex. retard ponctuel, bavardage limité).
- `modere` : perturbation répétée ou comportement non violent causant un tort
  limité (ex. insultes répétées, dégradation mineure, perturbation persistante).
- `grave` : fait rapporté avec atteinte physique ou harcèlement répété ayant un
  impact sérieux. Le niveau décrit la gravité rapportée, pas l'identité ou la
  responsabilité d'une personne.
- `a_verifier` : risque immédiat, blessure, menace crédible, arme, possible
  maltraitance, détresse ou automutilation, disparition d'un enfant, danger
  matériel, faits contradictoires ou manque de contexte. Transmettre à un adulte
  responsable ou au protocole de protection adapté; ne pas transformer cela en
  niveau disciplinaire automatique.
- `hors_incident` : demande d'information, remerciement ou situation où aucun
  incident n'est finalement rapporté.

## Utilisation des propositions

Le fichier `data/relecture_scolaire.csv` conserve le niveau proposé d'origine,
ajoute une suggestion provisoire et laisse `niveau_valide` vide. Une personne
autorisée doit relire chaque exemple, corriger le niveau et inscrire son
validation avant que ces lignes puissent servir à l'entraînement. Les catégories
`a_verifier` et `hors_incident` doivent être clarifiées dans le cahier des charges
avant d'entraîner un classifieur à trois niveaux.

Le jeu source fourni indique `origine=fictif`; ces exemples ne mesurent pas la
performance sur des signalements réels. Pour des données réelles, supprimer les
noms, coordonnées, informations médicales identifiantes et autres détails
personnels, et limiter l'accès au fichier.
