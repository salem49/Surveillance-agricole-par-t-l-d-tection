# Surveillance agricole par télédétection

## Tâche 3 — Automatisation DataOps et étude de la fusion multimodale

**Rapport technique — version de travail**

Module Deep Learning — Projet en binôme

Année universitaire 2026–2027

**Auteurs : Mohamed Aziz Hamdi et Salem Meriah.**

**Établissement : Université Sesame.**

---

## Résumé

Ce rapport décrit l’état observable du projet « Surveillance agricole par télédétection » pour la Tâche 3. Le dépôt contient une chaîne DataOps modulaire, des configurations YAML, neuf étapes déclarées dans le pipeline Python et DVC, des contrôles de qualité, une intégration continue définie et des composants de traçabilité. Les tests techniques vérifient une partie importante de ces mécanismes sur des exemples contrôlés et, lorsque les dépendances géospatiales sont disponibles, sur des fixtures synthétiques.

La possibilité d’une expérience de prédiction du rendement n’est toutefois pas établie. Le seul CSV de référence contient 28 242 lignes couvrant 1990–2013, mais l’année 2003 y est absente et les sources/licences doivent encore être confirmées. Aucun raster Sentinel-2 réel n’est présent. Les images configurées ciblent 2023, sans recouvrement temporel avec le CSV. Enfin, l’emprise image locale autour de Tunis ne peut pas être assimilée aux rendements nationaux par culture. Aucun jeu multimodal réel, temporel et géographique compatible n’est donc disponible dans l’état audité.

La partie Deep Learning se limite à un prototype NumPy de fusion précoce. Il concatène sept caractéristiques d’image et trois variables tabulaires, applique une couche cachée de 16 neurones, puis produit une sortie scalaire. Ses poids sont initialisés aléatoirement et ne sont jamais entraînés. MAE, RMSE et R² sont implémentées et testées sur des vecteurs contrôlés ; aucune performance agricole n’a été mesurée. Les baselines indépendantes et l’architecture entraînable restent des propositions.

**Mots-clés :** DataOps, DVC, qualité des données, télédétection, Sentinel-2, fusion multimodale, rendement agricole.

## 1. Introduction et objectifs

La Tâche 3 demande de rendre le flux de données automatisé, modulaire, testé, versionné et reproductible (Partie A), puis d’étudier une stratégie de fusion multimodale, de la justifier à partir des données et de proposer un algorithme précis (Partie B). Elle prévoit également un dépôt Git versionné, un rapport PDF de 10 à 15 pages et une démonstration de 5 à 10 minutes [1].

Le présent document distingue quatre niveaux de preuve :

1. **Implémenté** : le code ou la configuration existe.
2. **Testé unitairement** : un test contrôlé exerce le comportement.
3. **Exécuté de bout en bout** : une commande a réellement parcouru les étapes concernées.
4. **Expérimental/scientifique** : un modèle entraîné a été évalué sur des observations réelles compatibles.

Ces niveaux ne sont pas interchangeables. En particulier, le test d’une fonction ne prouve ni une exécution complète de DVC ni une performance de prédiction.

## 2. Contexte et continuité avec les Tâches 1 et 2

Le dépôt contient le code d’ingestion Sentinel, les modules d’ingestion tabulaire, de prétraitement et d’alignement, ainsi qu’un CSV de référence. Il ne contient pas de rapport ou de dossier distinct décrivant complètement les Tâches 1 et 2, leurs choix de collecte, les autorisations, les licences, les identifiants exacts des sources ou les sorties réellement produites alors. Le fichier historique de Sentinel conservé sous `Copernicus/` est visible, mais les éléments disponibles ne suffisent pas à reconstituer à eux seuls toute la documentation des deux tâches antérieures.

Par conséquent, ce rapport préserve leur code et n’attribue pas au projet une provenance, une licence ou un protocole de collecte qui ne sont pas établis dans le dépôt. Ces informations devront être ajoutées après consultation des livrables des Tâches 1 et 2 et validation par l’équipe.

## 3. Faisabilité et état des données

### 3.1 Données disponibles

| Élément observé | Contenu constaté | Portée et réserve |
|---|---|---|
| `data/reference/legacy_yield_df.csv` | 28 242 lignes, 101 zones, 10 cultures ; colonnes de zone, culture, année, rendement, pluie, pesticides et température. Période 1990–2013, avec 2003 absent. | CSV historique de référence ; provenance et licence restent à confirmer. Les clés `(Area, Item, Year)` comportent des répétitions dans ce fichier brut. Il ne doit pas être assimilé à la table normalisée de la chaîne. |
| Configuration des images | Sentinel-2 L2A, B04, B08 et SCL, emprise configurée autour de Tunis, fenêtre en 2023. | Ce sont des paramètres de collecte ; ils ne prouvent pas la présence de scènes téléchargées. |
| Données raster | Aucun raster Sentinel-2 réel n’est présent dans les données du projet audité. | Les tests géospatiaux utilisent un générateur synthétique quand les dépendances sont disponibles. Ces rasters ne sont pas des observations satellites. |
| Dataset multimodal | Aucun jeu réel appariant les deux modalités n’est présent. | Il ne peut pas être créé par jointure temporelle ou géographique artificielle. |

### 3.2 Compatibilité des modalités

Les données tabulaires couvrent 1990–2013 ; la fenêtre image configurée est en 2023. L’intersection des périodes est vide. Même si une source tabulaire plus récente était obtenue, les rendements décrits sont nationaux et par culture, tandis que l’image représente une emprise locale. Une correspondance entre ces unités n’est pas démontrée. De plus, les statistiques NDVI actuelles ne sont pas spécifiques à chaque culture : une même valeur locale ne peut pas être copiée sur plusieurs cultures pour simuler des observations indépendantes.

Les contrôles d’alignement bloquent l’absence de correspondance et refusent certaines duplications inter-cultures. Ce blocage est une protection scientifique, pas une erreur à contourner. Une future collecte devra fournir des observations partageant une période, une emprise ou unité agricole justifiable, une culture et une clé d’alignement explicite. La méthode exacte reste à définir avec l’équipe à partir des sources réellement accessibles.

**Conséquence :** aucune séparation train/validation/test issue de la configuration ne peut transformer les sources actuelles en dataset multimodal scientifique. Aucun entraînement, score, graphique de performance ou conclusion sur la prédiction du rendement n’est rapporté.

## 4. Partie A — Architecture DataOps

### 4.1 Organisation et configuration

Le dépôt sépare configuration (`configs/`), ingestion, prétraitement, validation, alignement, fusion, reporting et tests. Les profils YAML contiennent notamment chemins, emprise, période STAC, bandes, paramètres NDVI, variables de fusion et périodes temporelles. Un validateur rejette les configurations mal formées ou incohérentes. Les étapes ne lisent pas toutes les options possibles comme des paramètres libres : les schémas Sentinel et plusieurs invariants métier restent volontairement fixés dans le code.

### 4.2 Pipeline Python et DVC

Les neuf étapes sont déclarées dans le pipeline Python et dans `dvc.yaml` :

```mermaid
flowchart LR
  I[ingest] --> P[preprocess]
  I --> V[validate]
  T[tabular] --> V[validate]
  P --> V
  T --> A[align]
  P --> A
  V --> A
  A --> M[intermodal]
  A --> S[split]
  M --> S
  S --> F[fusion : vérification technique]
  I --> R[report]
  T --> R
  P --> R
  V --> R[report]
  A --> R
  M --> R
  S --> R
  F --> R
```

Ce schéma représente le DAG déclaré dans `dvc.yaml`. L’orchestrateur Python appelle les neuf étapes séquentiellement dans l’ordre défini par `ALL_STEPS` dans `src/pipeline.py` : `ingest`, `tabular`, `preprocess`, `validate`, `align`, `intermodal`, `split`, `fusion`, puis `report`. DVC détermine un ordre topologique à partir des dépendances : les sorties de validation (`reports/stage_stats/validate.json`) et de contrôle intermodal (`reports/stage_stats/intermodal.json`) sont des dépendances explicites de `align` et `split`. Les stages indépendants peuvent être planifiés sans imposer l’ordre séquentiel complet de Python. Cette cohérence est vérifiée statiquement ; le CLI DVC n’a pas été exécuté.

Les étapes et leur rôle sont :

| Étape | Fonction | Dépendances/sorties principales déclarées |
|---|---|---|
| `ingest` | Recherche et ingestion des scènes selon le profil. | Configuration et code d’ingestion → `data/raw/sentinel`, statistiques et manifeste d’étape. |
| `tabular` | Normalisation des sources tabulaires. | CSV bruts et configuration → `data/interim/tabular.csv`. |
| `preprocess` | Calcul des statistiques NDVI et artefacts d’image. | B04/B08/SCL et configuration → `data/interim/ndvi`. |
| `validate` | Contrôles de la table, des rasters et du NDVI. | Sources/intermédiaires → `reports/quality_raw.json`. |
| `align` | Jointure stricte sur les clés configurées et rapport de couverture. | Table et caractéristiques image → `data/processed/dataset.csv`, couverture. |
| `intermodal` | Validation des modalités et des valeurs de chaque ligne. | Dataset aligné → statistiques et manifeste. |
| `split` | Séparation temporelle à années explicites. | Dataset et années configurées → `train.csv`, `val.csv`, `test.csv`. |
| `fusion` | Passe avant de contrôle, poids aléatoires. | Partitions → `fusion_forward.json`, statistiques et manifeste. |
| `report` | Data card, rapport HTML et statistiques finales. | Statistiques des étapes précédentes → artefacts de rapport. |

À la date de cet audit, plusieurs sources, configurations et tests du checkout sont encore modifiés ou non suivis ; aucun tag local `task3` n’a été détecté. Le dépôt n’est donc pas présenté comme une livraison Git finalisée.

Le pipeline Python prend en charge une exécution ciblée et un mode de stage destiné à DVC. La correspondance des neuf noms d’étapes, paramètres, dépendances et sorties a été vérifiée statiquement et par test. Le CLI DVC n’était pas disponible dans l’environnement audité : aucune commande `dvc dag`, `dvc status` ou `dvc repro` n’est revendiquée comme exécutée. La configuration déclare les paramètres, dépendances et sorties de chaque stage selon le modèle de pipeline documenté par DVC [11]. Elle prévoit notamment que `split.train_years`, `split.val_years` et `split.test_years` soient suivis ; cela doit être conservé lors de toute évolution.

### 4.3 Ingestion, prétraitement et contrôles qualité

La branche image est conçue pour les bandes Sentinel-2 B04 (rouge), B08 (proche infrarouge) et SCL (classification de scène). Le prétraitement applique l’offset configuré, masque des classes SCL, calcule le NDVI `(B08 − B04) / (B08 + B04)` et résume l’emprise par des statistiques fixes. Les contrôles image vérifient la présence des bandes, CRS, dimensions/grilles et cohérence géométrique. Les contrôles NDVI vérifient notamment valeurs finies, bornes, proportions et nombre de pixels valides.

La branche tabulaire normalise les colonnes et combine les sources attendues pour obtenir rendement, pluie, pesticides et température. Les contrôles vérifient schéma, clés, doublons, valeurs numériques, valeurs manquantes, plages configurées et valeurs finies. Le dataset intermodal est également contrôlé pour les clés, la cible et les caractéristiques des deux modalités. Les contrôles de l’alignement empêchent une jointure vide d’être considérée comme un succès et refusent de réutiliser une caractéristique d’image non spécifique à la culture pour plusieurs lignes de rendement.

### 4.4 Découpage temporel

Le profil réel explicite train 1990–2009, validation 2010–2011 et test 2012–2013. Le profil de démonstration utilise 2008–2009, 2010–2011 et 2012–2013. Les périodes doivent être strictement ordonnées et sans chevauchement. Une année présente mais non configurée est bloquante ; une année configurée mais sans observation est signalée dans `missing_configured_years` sans fabriquer de ligne. Une partition vide reste bloquante. Aucune taille minimale scientifique par partition n’est fixée ; le contrôle assure uniquement la non-vacuité.

Cette séparation temporelle n’est pas une évaluation réelle : les données multimodales compatibles ne sont pas disponibles. Le CSV historique ne contient pas l’année 2003, mais cette absence ne justifie ni interpolation ni réplication. La nouvelle politique permet au split de signaler l’année manquante et de continuer si les partitions contiennent des observations réelles.

### 4.5 Traçabilité, rapports et CI

Le module de traçabilité calcule un SHA-256 du contenu complet de chaque fichier, journalise la taille, consigne les dépendances runtime, le commit Git, la configuration, les entrées et les résultats d’étapes. Le mode DVC prévoit un manifeste déterministe par stage. Les fonctions de reporting génèrent une data card, un HTML de qualité et des statistiques JSON. Ces sorties ne sont pas présentes dans le dépôt audité : le code de génération et les tests ne prouvent pas qu’elles ont été produites lors d’une exécution complète.

Le workflow GitHub Actions déclaré installe les dépendances, charge les configurations, exécute Ruff, compile les sources, génère explicitement les fixtures synthétiques, lance les tests et prévoit un pipeline hors-ligne sur l’échantillon. Aucun journal d’exécution GitHub n’a été fourni. Dans l’environnement local audité, les dépendances géospatiales n’étaient pas disponibles et les tests concernés ont été ignorés. Le dépôt ne contient ni remote DVC configuré, ni données brutes suivies par DVC, ni preuve de récupération distante.

### 4.6 Matrice de conformité indicative

Le cahier des charges développe les principes A.1, les huit items A.2, les outils A.3 et les niveaux A.4. La décomposition en lignes ci-dessous est un outil de rédaction et **ne constitue pas une grille de notation officielle**.

| Critère regroupé | État observable | Statut | Limite |
|---|---|---|---|
| Structure et modularité | Modules par fonction et modalité. | Réalisé | Le code historique reste présent ; continuité des Tâches 1/2 à documenter. |
| Configuration externalisée | Deux profils et validation YAML. | Partiellement réalisé | Versions de dépendances non totalement figées. |
| Commande de pipeline | CLI et cibles Makefile. | Partiellement réalisé | Exécution bout en bout réelle non prouvée. |
| Graphe d’orchestration | Neuf étapes Python/DVC, dépendances et sorties déclarées. | Partiellement réalisé | CLI DVC non exécuté. |
| Versionnement et récupération des données | Procédure décrite. | Non réalisé | Remote, suivi DVC des données et `dvc pull` absents/non vérifiés. |
| Qualité de chaque modalité | Contrôles de schéma, numériques, géométriques et NDVI. | Partiellement réalisé | Pas de validation complète sur données réelles ; tests géospatiaux ignorés localement. |
| Cohérence intermodale et fuite | Jointure et séparation temporelles bloquantes. | Partiellement réalisé | Aucune donnée réelle compatible pour les éprouver de bout en bout. |
| Intégration continue | Workflow CI défini. | Partiellement réalisé | Exécution GitHub non attestée. |
| Logs et provenance SHA-256 | Code et tests de fingerprint/manifestes. | Partiellement réalisé | Aucun manifeste réel archivé. |
| Data card et rapport qualité | Générateurs et tests disponibles. | Partiellement réalisé | Artefacts générés absents ; licences à confirmer. |
| Préparation de train/evaluate/suivi expérimental | Composants préparatoires : emplacement de vérification de fusion, métriques disponibles et protocole futur documenté. | Partiellement réalisé (préparation uniquement) | Les étapes `train` et `evaluate` sont absentes ; MLflow, W&B ou un autre outil de suivi expérimental n’est pas intégré. Aucun entraînement ni suivi d’expérience n’a été effectué [10]. |

## 5. Partie B — Étude et prototype de fusion multimodale

### 5.1 Repères bibliographiques et familles de fusion

La littérature multimodale distingue les difficultés de représentation, d’alignement, de fusion et de transfert entre modalités [2]. Les méthodes ci-dessous sont un panorama conceptuel ; aucune méthode hors concaténation précoce de caractéristiques n’est implémentée ici. Les pratiques de reproductibilité, d’automatisation et de traçabilité s’inscrivent dans le contexte MLOps décrit par Kreuzberger et al. [10].

| Famille | Principe | Avantages potentiels | Limites et conditions d’usage |
|---|---|---|---|
| Fusion précoce | Combiner les entrées ou caractéristiques avant le prédicteur principal, par concaténation, somme ou produit. | Simple, peu de composants ; convient à des caractéristiques déjà alignées et de dimensions maîtrisées. | Sensible aux échelles, dimensions et données manquantes ; les interactions sont apprises par les couches suivantes. |
| Fusion tardive | Modèles unimodaux séparés ; agréger ensuite scores ou prédictions, par moyenne pondérée, vote ou stacking. | Chaque branche peut être développée indépendamment ; tolérance potentielle à une branche indisponible si la règle d’agrégation le prévoit. | Demande des branches unimodales entraînées et calibrées ; perte d’interactions fines ; l’agrégateur doit être validé. |
| Fusion intermédiaire | Encodeurs propres aux modalités, puis fusion de représentations latentes, par concaténation ou module appris. | Représentations adaptées à chaque modalité et interactions apprises. | Besoin de données appariées, entraînement plus complexe, risque de surapprentissage. |
| Fusion bilinéaire et tensorielle | Produire des interactions multiplicatives ; TFN explicite les termes unimodaux et croisés ; LMF factorise le tenseur ; MCB/MFB sont des variantes de pooling bilinéaire [3, 4]. | Modélise des interactions d’ordre supérieur. | Croissance du nombre de paramètres et calcul ; intérêt dépendant des dimensions et du volume d’échantillons. |
| Attention croisée et Transformers | Une modalité interroge les représentations d’une autre par attention ; MulT traite des séquences temporelles non alignées [7]. | Relations intermodales flexibles, particulièrement avec des séquences. | Coût mémoire/calcul et dépendance à des données appariées suffisamment riches ; le modèle ne remplace pas une définition de l’unité d’alignement. |
| Goulots d’attention | Les échanges intermodaux transitent par un petit nombre de latents d’attention [8]. | Réduit certaines interactions quadratiques et concentre les échanges. | Complexité et bénéfice dépendent de la tâche ; les démonstrations originales concernent notamment l’audio-vidéo. |
| GMU et FiLM | GMU utilise des portes apprises entre modalités ; FiLM module affine les activations d’une branche à partir d’un signal conditionnant [5, 6]. | Contrôle appris de l’influence conditionnelle des modalités. | Nécessite entraînement et supervision cohérente ; ne correspond pas à une simple mise à zéro. |
| Alignement contrastif (ex. CLIP) | Apprendre des représentations communes en rapprochant les paires positives et séparant les négatives [9]. | Pré-entraînement à grande échelle, transfert vers de nouvelles tâches. | Requiert des paires pertinentes et nombreuses ; texte-image n’est pas directement l’équivalent de raster-rendement. |
| Fusion par graphes | Représenter des modalités/entités en nœuds et leurs liens en arêtes, puis propager l’information par un réseau de graphes. | Explicite les relations structurées entre entités ou modalités. | La construction du graphe et les relations doivent être justifiées ; elles ne sont pas fournies par le dataset actuel. |
| Modalités manquantes | Masques explicites, entraînement avec dropout de modalité, branches de secours ou modèles conditionnés par les modalités disponibles. | Peut rendre l’inférence plus robuste si les absences correspondent à l’usage réel. | Chaque mécanisme nécessite un protocole d’entraînement et d’évaluation sur absences représentatives ; remplacer par zéro ne suffit pas. |

Les méthodes n’ont pas été évaluées sur ce projet. Les différences de granularité, d’échelle, d’alignement, de disponibilité des modalités et de taille du jeu déterminent leur pertinence. Ici, l’impossibilité de construire les paires réelles prime sur le choix d’un mécanisme de fusion.

### 5.2 Architecture actuellement implémentée

Les entrées sont sept statistiques d’image — NDVI moyen, médiane, p10, p90, écart-type, fraction au-dessus du seuil et ratio masqué — et trois variables tabulaires : pluie, pesticides et température. Les noms et leur ordre sont configurés. Le prototype ajuste des moyennes/écarts-types sur train pour sa vérification technique, transforme les entrées test et effectue un passage avant avec paramètres aléatoires.

```text
x_image ∈ R^(B×7)      x_tabulaire ∈ R^(B×3)
x = concat(x_image, x_tabulaire) ∈ R^(B×10)
h = ReLU(x W1 + b1)     h ∈ R^(B×16)
y_hat = h W2 + b2       y_hat ∈ R^B
```

`B` désigne le nombre de lignes du batch. Le code valide le rang, le nombre de colonnes, les tailles de batch, les valeurs finies et la forme de sortie. Les poids sont initialisés avec une graine, mais aucune perte, rétropropagation, mise à jour, sauvegarde ou chargement de poids n’existe. Le rapport du passage avant marque explicitement `scientific_evaluation=false` et `training_performed=false` ; il ne rapporte pas de métrique de prédiction.

Les masques facultatifs sont des vecteurs binaires par ligne. Ils multiplient une modalité par zéro ou un. Ce mécanisme est déterministe et non appris : il ne s’agit ni d’un mécanisme d’attention, ni d’un jeton absent entraîné, ni d’une baseline indépendante.

### 5.3 Architecture future proposée — non implémentée

Une architecture expérimentale ne pourra être figée qu’après validation des données et de l’unité d’observation. À titre de structure de travail, et sans préjuger des données finales :

```mermaid
flowchart LR
  I[Raster/indices par unité réelle] --> EI[Encodeur image à choisir]
  T[Variables tabulaires de la même unité] --> ET[Encodeur tabulaire à choisir]
  EI --> C[Concaténation latente proposée]
  ET --> C
  C --> H[Tête de régression proposée]
  H --> Y[Prédiction rendement]
```

Les dimensions d’encodeurs, le recours à un modèle pré-entraîné, le niveau de gel/affinage, l’éventuelle gestion apprise des absences et les pertes auxiliaires restent à décider avec les données réelles. Une baseline fusion simple pourrait utiliser `z = [E_image(x_image); E_tabulaire(x_tabulaire)]`, puis une tête de régression. Pour une cible continue, une perte MSE est un point de départ possible, mais elle n’a pas été sélectionnée ni implémentée dans le projet.

Pseudo-algorithme proposé, à valider avant expérimentation :

```text
Entrées : paire réelle (x_image, x_tabulaire, y), encodeurs E_i, E_t,
          fusion F, tête H, masque de disponibilité m
1. h_i ← E_i(x_image) si la modalité image est disponible
2. h_t ← E_t(x_tabulaire) si la modalité tabulaire est disponible
3. vérifier que les deux représentations correspondent à la même unité observée
4. z ← F(h_i, h_t, m)
5. ŷ ← H(z)
6. calculer L(ŷ, y) sur les seules observations d’entraînement
7. rétropropager et mettre à jour les paramètres appris
8. sélectionner les hyperparamètres sur validation ; évaluer une fois sur test verrouillé
```

Ce pseudo-algorithme n’est pas exécuté et ne définit pas encore une politique de modalité absente.

### 5.4 Métriques, baselines et protocole à venir

Les fonctions disponibles sont :

\[
\operatorname{MAE}=\frac{1}{n}\sum_i |y_i-\hat y_i|,\qquad
\operatorname{RMSE}=\sqrt{\frac{1}{n}\sum_i(y_i-\hat y_i)^2},\qquad
R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}.
\]

MAE et RMSE s’expriment dans l’unité de la cible ; R² est sans unité et retourne `None` si la cible est constante. Les tests valident des exemples numériques contrôlés, des entrées vides, des dimensions incompatibles et des valeurs non finies. Il n’existe pas de métrique calculée sur des prédictions agricoles.

Baselines indépendantes envisagées, à entraîner sur les mêmes observations réelles et le même protocole :

1. **Tabulaire seule** : modèle entraînable utilisant seulement les variables tabulaires.
2. **Image seule** : modèle entraînable utilisant seulement les images ou caractéristiques image validées.
3. **Fusion** : modèle entraînable utilisant les deux modalités appariées.

Un protocole futur peut réserver des années récentes au test, sélectionner les réglages sur validation, ajuster toute normalisation uniquement sur train et rapporter MAE/RMSE/R² sur le test verrouillé. Il devra définir l’unité spatiale, la cible/culture, le traitement des absences, les graines, les versions logicielles, les ablations et la règle d’alignement avant tout calcul. Ces étapes restent conditionnelles à la disponibilité de données compatibles ; aucun résultat n’est anticipé.

## 6. Vérifications et résultats techniques

Les derniers résultats consignés à l’étape 3.4 sont :

| Vérification | Résultat | Interprétation |
|---|---:|---|
| `pytest -q -rs` | 59 réussis, 6 ignorés | Tests unitaires et statiques réussis ; les tests ignorés dépendent des composants géospatiaux et du pipeline sample. |
| `python -m compileall -q src tests scripts` | Réussi | Vérification syntaxique, pas validation fonctionnelle de toutes les étapes. |
| Chargement des deux configurations YAML | Réussi | Les profils réel et sample satisfont le contrat du validateur. |
| Cohérence des neuf étapes Python/DVC et paramètres de split | Vérifiée statiquement et par test | Cela ne vaut pas exécution du CLI DVC. |
| Test de split historique | 23 233 train, 2 490 validation, 2 519 test | Contrôle de routage temporel sur le CSV de référence ; il ne valide ni la qualité agronomique du CSV ni l’existence ou la validité d’un dataset agricole multimodal. Ce n’est pas une évaluation de modèle. L’année 2003 est signalée, aucune ligne n’est créée. |
| `git diff --check` | Réussi, avertissement LF/CRLF sur `dvc.yaml` | Pas d’erreur de whitespace détectée. |
| Ruff | Non exécuté | L’exécutable n’était pas disponible dans l’environnement audité. |
| CLI DVC (`dvc dag`, `dvc repro`) | Non exécuté | DVC n’était pas disponible ; les données et le remote nécessaires ne sont pas configurés. |
| Pipeline sample géospatial | Non vérifié en bout en bout | Les dépendances géospatiales manquaient localement ; les tests concernés ont été ignorés. |

Ces résultats n’établissent pas le succès d’une exécution réelle complète ni une performance du prototype.

## 7. Limites opérationnelles et scientifiques

1. **Données** : absence de rasters réels, de sources brutes normalisées et de dataset apparié ; provenance/licences du CSV à confirmer.
2. **Temps** : configuration image 2023 versus table 1990–2013 ; aucune intersection.
3. **Espace et culture** : emprise locale autour de Tunis versus rendements nationaux par culture ; caractéristiques d’image non spécifiques à chaque culture.
4. **Modèle** : poids aléatoires, aucune optimisation, aucun entraînement, aucune sauvegarde de modèle.
5. **Évaluation** : aucune baseline indépendante entraînée, aucun score de rendement, aucune ablation ni courbe d’apprentissage.
6. **Opérations** : DVC remote, récupération des données, CI GitHub et pipeline complet non attestés dans l’environnement audité.
7. **Continuité documentaire** : les livrables descriptifs complets des Tâches 1 et 2 ne sont pas inclus dans les fichiers consultés ; ils sont nécessaires pour compléter les sources, licences et décisions antérieures.

## 8. Perspectives et conditions préalables

Avant une expérimentation, l’équipe devra obtenir et valider des observations image et rendement compatibles dans le temps et l’espace, définir une unité d’observation justifiable et éviter toute duplication d’une caractéristique d’emprise entre cultures. Il faudra ensuite vérifier les clés, compléter les informations de provenance/licence, tester le pipeline sample dans un environnement géospatial fonctionnel, choisir un remote DVC réel sans secrets dans Git et exécuter la CI.

Après ces étapes seulement, un protocole entraînable pourra préciser les branches, les baselines, la perte, le traitement des modalités absentes, l’usage d’une validation temporelle et l’évaluation finale. L’étape actuelle constitue une préparation DataOps et une étude de faisabilité, pas une expérimentation de rendement.

## 9. Conclusion

Le projet possède une structure DataOps substantielle : modules, configurations, neuf étapes orchestrées déclarativement, contrôles qualité, tests, CI définie et mécanismes de traçabilité. Plusieurs éléments restent cependant seulement codés ou statiquement vérifiés ; le versionnement effectif des données, la récupération distante, l’exécution DVC et la CI en ligne ne sont pas démontrés.

La fusion multimodale est un prototype technique explicite, à poids aléatoires, sans apprentissage. Les fonctions de métriques sont disponibles mais aucune performance scientifique n’a été calculée. Les données présentes ne permettent pas de construire un jeu multimodal valide. Le résultat défendable de cette étape est donc la mise en place de contrôles qui empêchent une expérimentation artificielle, et l’identification des données et validations encore nécessaires.

## Références

Les références ci-dessous ont été vérifiées à partir des notices d’éditeur, actes de conférence ou dépôts institutionnels. Elles documentent l’état de l’art général ; elles ne constituent pas des résultats obtenus sur ce projet.

1. **Cahier des charges Tâche 3.** *Automatisation DataOps du pipeline & étude de la fusion de données multimodales*, Module Deep Learning, A.U. 2026–2027, 6 p. Document fourni avec le projet.
2. T. Baltrušaitis, C. Ahuja, L.-P. Morency. “Multimodal Machine Learning: A Survey and Taxonomy.” *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 41(2), 423–443, 2019. [doi:10.1109/TPAMI.2018.2798607](https://doi.org/10.1109/TPAMI.2018.2798607).
3. A. Zadeh et al. “Tensor Fusion Network for Multimodal Sentiment Analysis.” *Proceedings of EMNLP 2017*, 1103–1114. [doi:10.18653/v1/D17-1115](https://doi.org/10.18653/v1/D17-1115).
4. Z. Liu et al. “Efficient Low-rank Multimodal Fusion With Modality-Specific Factors.” *Proceedings of ACL 2018*, 2247–2256. [doi:10.18653/v1/P18-1209](https://doi.org/10.18653/v1/P18-1209).
5. John Edison Arevalo Ovalle, Thamar Solorio, Manuel Montes-y-Gómez, Fabio A. González. “Gated Multimodal Units for Information Fusion.” *International Conference on Learning Representations (ICLR)*, 2017. [arXiv:1702.01992](https://arxiv.org/abs/1702.01992).
6. E. Perez et al. “FiLM: Visual Reasoning with a General Conditioning Layer.” *Proceedings of the AAAI Conference on Artificial Intelligence*, 32(1), 2018. [doi:10.1609/aaai.v32i1.11671](https://doi.org/10.1609/aaai.v32i1.11671).
7. Y.-H. H. Tsai et al. “Multimodal Transformer for Unaligned Multimodal Language Sequences.” *Proceedings of ACL 2019*, 6558–6569. [doi:10.18653/v1/P19-1656](https://doi.org/10.18653/v1/P19-1656).
8. A. Nagrani et al. “Attention Bottlenecks for Multimodal Fusion.” *Advances in Neural Information Processing Systems 34*, 2021. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2021/hash/76ba9f564ebbc35b1014ac498fafadd0-Abstract.html).
9. A. Radford et al. “Learning Transferable Visual Models From Natural Language Supervision.” *Proceedings of the 38th International Conference on Machine Learning*, PMLR 139, 8748–8763, 2021. [PMLR paper](https://proceedings.mlr.press/v139/radford21a.html).
10. D. Kreuzberger, N. Kühl, S. Hirschl. “Machine Learning Operations (MLOps): Overview, Definition, and Architecture.” *IEEE Access*, 11, 31866–31879, 2023. [doi:10.1109/ACCESS.2023.3262138](https://doi.org/10.1109/ACCESS.2023.3262138).
11. Data Version Control (DVC). “Defining Pipelines” and “Parameters,” documentation officielle. [Pipelines](https://dvc.org/doc/user-guide/pipelines/defining-pipelines), [parameters](https://dvc.org/doc/command-reference/params). Consultées pour décrire les déclarations de paramètres et de dépendances DVC ; elles ne prouvent pas que DVC a été exécuté dans ce dépôt.

\n