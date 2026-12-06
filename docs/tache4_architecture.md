# Tâche 4 — Architecture d'entraînement et d'évaluation

## Statut du document

Ce document décrit le code livré et ses vérifications techniques. Il ne rapporte aucune performance scientifique. Les jeux de démonstration et les lignes synthétiques utilisées dans le smoke test servent uniquement aux tests.

## Objectif et état des données

La cible configurée est `yield_hg_ha`. Les entrées tabulaires sont `rain_mm`, `pesticides_t` et `avg_temp`. La branche image reçoit sept statistiques agrégées de NDVI pré-calculées; elle ne reçoit pas directement un raster et ne comprend pas de CNN. Le dépôt ne contient pas de raster Sentinel-2 réel. Le CSV historique s'arrête à 2013, tandis que les images configurées concernent 2023. L'emprise configurée autour de Tunis n'est pas démontrée comme représentative des rendements nationaux par culture et les caractéristiques image ne sont pas spécifiques à une culture.

En conséquence, il n'existe pas de dataset multimodal réel compatible pour entraînement ou évaluation. La configuration conserve `training.scientific_data_approved: false`; les garde-fous intermodal et temporel restent actifs. Aucun score affiché lors d'un smoke test synthétique ne peut être interprété comme une performance agricole.

## Organisation logicielle

| Composant | Fichier | État |
|---|---|---|
| Dataset CSV, identifiants et masque de présence | `src/training/data.py` | Implémenté; rejette les valeurs partielles/non finies; autorise une modalité entièrement absente |
| Modèles image, tabulaire et fusion directe | `src/training/models.py` | Quatre architectures distinctes entraînables |
| Boucle d'entraînement et suivi MLflow | `src/training/engine.py` | Implémentée, avec garde d'approbation scientifique |
| CLI d'entraînement | `src/training/cli.py` | Implémentée |
| Évaluation sur test verrouillé | `src/evaluation/engine.py` | Implémentée, avec MAE, RMSE, R² et scénarios de masque |
| CLI d'évaluation | `src/evaluation/cli.py` | Implémentée |
| Orchestration Python/DVC | `src/pipeline.py`, `dvc.yaml` | Étapes `train` et `evaluate` ajoutées après `split` |

Les paramètres des modèles et de l'entraînement se trouvent dans `configs/params.yaml` et `configs/params.sample.yaml`. Le profil réel garde l'approbation scientifique désactivée. La configuration sample est limitée aux fichiers de test.

## Jeu d'observations et prétraitement

`MultimodalCSVDataset` renvoie les valeurs image et tabulaires, une cible, un masque `[image, tabulaire]` et la clé `(Area, Item, Year)`. Une modalité manquante en entier est codée par un vecteur nul et un masque à zéro. Des valeurs manquantes partielles dans une modalité sont rejetées : aucune imputation n'est inventée. Un échantillon où les deux modalités manquent est également rejeté.

Les moyennes et écarts-types des variables sont estimés seulement sur les lignes train où la modalité correspondante est présente. La cible est centrée et réduite sur train pour optimiser la régression; les prédictions sont reconverties dans l'unité originale. Les scalers et leurs statistiques sont sauvegardés dans chaque checkpoint. Aucun réglage n'est sélectionné sur le test.

## Modèles implémentés

Soient `xᵢ` les sept variables image, `xₜ` les trois variables tabulaires, `mᵢ,mₜ ∈ {0,1}` les indicateurs de présence et `y` la cible.

1. **Image seule** : perceptron multicouche sur `mᵢ xᵢ`.
2. **Tabulaire seule** : perceptron multicouche sur `mₜ xₜ`.
3. **Fusion simple** : concaténation des entrées normalisées et des indicateurs de présence, suivie d'un MLP.
4. **Fusion à encodeurs séparés** : deux encodeurs MLP produisent `zᵢ = fᵢ(xᵢ)` et `zₜ = fₜ(xₜ)`. Si une modalité manque, une représentation manquante apprise remplace son encodage. La tête de régression reçoit `[zᵢ,zₜ,mᵢ,mₜ]`.

La quatrième option matérialise l'architecture candidate de la Tâche 3; son choix n'a pas été confirmé expérimentalement. Les quatre architectures ont des poids séparés et sont entraînées indépendamment.

## Perte, sélection et évaluation

La boucle minimise l'erreur quadratique moyenne sur la cible standardisée :

`L_MSE = (1/N) Σᵢ (ŷᵢ − yᵢ)²`.

L'arrêt anticipé surveille le MAE en unités originales sur validation et conserve le checkpoint ayant le meilleur MAE de validation. Le découpage temporel provient uniquement des fichiers `train.csv`, `val.csv` et `test.csv` produits en amont; ce code ne crée pas de nouvelles partitions. Les quatre modèles sont évalués sur ce même test. Pour la fusion à encodeurs séparés, l'évaluation inclut aussi les masques image absente et tabulaire absente.

Les fonctions implémentées sont `MAE = mean(|y−ŷ|)`, `RMSE = sqrt(mean((y−ŷ)²))` et `R² = 1−Σ(y−ŷ)²/Σ(y−ȳ)²`. MAE/RMSE restent dans l'unité de la cible; R² est sans unité et retourne `null` si la cible test est constante. Le résumé complet est séparé du fichier plat numérique utilisé par DVC; les métriques produites sur les fixtures ne sont que des vérifications de fonctionnement.

## Reproductibilité et suivi

Chaque variante est entraînée avec trois graines dans le profil réel configuré (42, 43, 44); le profil sample n'utilise qu'une graine pour un smoke test rapide. L'évaluation expose les résultats par graine, puis leur moyenne et écart-type d'échantillon. Ces résumés ne sont pas un test de significativité. Les artefacts d'entraînement incluent les checkpoints, les courbes train/validation, les paramètres, l'auteur configuré, le commit Git, les SHA-256 des CSV train/validation et de la configuration, le temps et la mémoire RSS maximale échantillonnée. Le compteur de mémoire CUDA est enregistré lorsqu'il est utilisé. MLflow stocke paramètres, tags, métriques par époque et artefacts dans une base SQLite locale; aucun secret ou serveur distant n'est défini.

L'étape DVC `train` dépend des splits et du contrôle intermodal; elle produit checkpoints et courbes. L'étape `evaluate` consomme le test et les modèles et déclare `reports/metrics.json` comme métriques DVC. Le stage `report` consomme les statistiques train/evaluate et leurs rapports. Ces déclarations n'attestent pas l'exécution du CLI DVC ni d'un pipeline complet.

## Barrière entre smoke test et expérience scientifique

Le mode synthétique exige la commande explicite `--smoke-test-only`, le profil `configs/params.sample.yaml` et des sorties dans `tests/fixtures/`. Il ajoute `synthetic_test_only=true` et `scientific_evaluation=false` aux artefacts et tags MLflow. Le mode normal refuse de démarrer si l'approbation explicite est désactivée, si le profil sample est utilisé ou si la sortie du contrôle intermodal manque/est vide/est en échec.

Exemples de commandes prévues :

```powershell
python scripts/make_sample_data.py
python -m src.pipeline --config configs/params.sample.yaml --offline --smoke-test-only
python -m src.training.cli --config configs/params.sample.yaml --smoke-test-only
python -m src.evaluation.cli --config configs/params.sample.yaml --smoke-test-only
```

La génération de données sample ne transforme pas ces valeurs en observations réelles. Le pipeline complet requiert les dépendances géospatiales du projet; sans elles, seules les vérifications indépendantes du raster restent disponibles.

## Vérification constatée dans cet environnement

Avec Python 3.13, `pytest -q -rs` a exécuté 69 tests réussis et ignoré 6 tests dépendants de `rasterio`. Les tests de modèle vérifient tailles, sorties finies et gradients; le smoke test d'entraînement/évaluation utilise un petit CSV synthétique et vérifie les tags anti-confusion. `compileall`, la validation des deux fichiers YAML et `git diff --check` réussissent. Ruff et le CLI DVC ne sont pas disponibles ici. Le pipeline géospatial sample n'a pas été exécuté parce que `rasterio` est absent.

## Protocole pour une expérience scientifique

1. Obtenir les rendements et les covariables à une résolution géographique et sur des années justifiées par les images disponibles.
2. Définir l'unité d'observation et la culture cible; établir que les caractéristiques image correspondent à la même unité et à la même culture.
3. Valider sources, licences, couverture, CRS, résolution, nuages/NoData et clés de jointure.
4. Exécuter avec succès les contrôles DataOps, y compris le contrôle intermodal et le split temporel.
5. Faire approuver la validité du jeu avant de changer `scientific_data_approved`.
6. Fixer la sélection sur validation, garder le test verrouillé et conduire plusieurs graines avant toute comparaison ou conclusion.
7. Exécuter DVC/CI avec les outils réellement installés, puis archiver les artefacts, le commit et la version des données.

En l'absence de ces données et validations, baselines, fusion, métriques agricoles et comparaison de méthodes ne sont pas évaluées scientifiquement.
