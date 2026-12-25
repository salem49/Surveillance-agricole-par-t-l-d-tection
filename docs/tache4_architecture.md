# Tâche 4 — Architecture d'entraînement et d'évaluation

## Statut du document

Ce document décrit le code livré et ses vérifications techniques. Il ne rapporte aucune performance scientifique. Les jeux de démonstration et les lignes synthétiques utilisées dans le smoke test servent uniquement aux tests.

## Objectif et état des données

La cible configurée est `yield_hg_ha`. Les entrées tabulaires sont `rain_mm`, `pesticides_t` et `avg_temp`. La branche image reçoit sept statistiques agrégées de NDVI pré-calculées; elle ne reçoit pas directement un raster et ne comprend pas de CNN. Le pipeline a téléchargé et prétraité trois scènes Sentinel-2 L2A réelles de 2023 (neuf GeoTIFF). Le tableau contient 13 130 lignes complètes pour 101 pays, de 1990 à 2013. Le contrôle DVC `align` a confirmé zéro correspondance : les scènes portent la zone `Tunis_bbox`, tandis que les lignes tabulaires portent des pays, et les périodes ne se recouvrent pas. L'emprise locale autour de Tunis n'est pas démontrée comme représentative des rendements nationaux par culture; les caractéristiques image ne sont pas spécifiques à une culture.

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
| Contrôle autonome des seuils | `scripts/check_alignment.py` | Vérifie tailles, `≥10/an`, doublons et années configurées |
| Optimisation TPE + pruning | `src/training/optimize.py` | 4 variantes à budget comparable sur validation uniquement, MLflow, robustesse |
| Agrégation Partie E | `src/evaluation/aggregate.py` | Reliefs image_only/tabular_only/simple_fusion/selected_fusion, Wilcoxon, JSON + Markdown |
| Démo CLI | `src/demo.py` | Prédictions sur le test verrouillé et affichage du tableau Partie E |
| Intégration continue | `.github/workflows/ci.yml` | Graphe DVC, tests, smoke, agrégation, tags anti-confusion |

Les paramètres des modèles et de l'entraînement se trouvent dans `configs/params.yaml` et `configs/params.sample.yaml`. Le profil réel garde l'approbation scientifique désactivée tant que les seuils de split ne sont pas validés. La configuration sample est limitée aux fichiers de test.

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

L'étape DVC `train` dépend des splits et du contrôle intermodal; elle produit checkpoints et courbes. L'étape `evaluate` consomme le test et les modèles et déclare `reports/metrics.json` comme métriques DVC. Le stage `report` consomme les statistiques train/evaluate et leurs rapports. Le 7 décembre 2026, `dvc repro` a sauté les étapes `ingest`, `tabular`, `preprocess` et `validate` car elles étaient à jour dans le cache, puis a lancé `align`. La barrière a échoué avec zéro correspondance; DVC a arrêté le pipeline avant `intermodal`, `split`, `train` et `evaluate`.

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

Un smoke test synthétique d'entraînement/évaluation a vérifié le chemin technique et le suivi local MLflow; il n'utilise qu'une graine et ne constitue pas un résultat scientifique. Un run `dvc repro` a ensuite été exécuté le 7 décembre 2026 : les étapes amont étaient à jour dans le cache, puis `align` a échoué avec zéro ligne jointe (`Tunis_bbox`/2023 contre des pays/1990–2013). Le pipeline s'est arrêté avant `train` et `evaluate`; les trois graines 42, 43 et 44 sont configurées mais n'ont pas été exécutées sur des données réelles. Une compilation `compileall` a réussi après résolution des conflits Git. Un run antérieur de `pytest -q -rs` sous Python 3.13 avait indiqué 69 tests réussis et 6 ignorés; la suite complète n'a pas été relancée pour cette mise à jour. Aucun `dvc exp run` ni run CI hébergé n'est attesté.

## Protocole pour une expérience scientifique

1. Unifier l'unité d'observation : `(Area, Item, Year)` avec `Item = Wheat`, les rendements de `wheat_yields.csv` et les covariables de `nasa_power.csv` récupérés sur la même Year.
2. Construire vingt emprises de ±0,06° autour des centres `Latitude/Longitude` de `nasa_power.csv`, interroger le catalogue STAC Planetary Computer (couvre 2017–2024, contrairement à earth-search v1) et ne retenir que les scènes Sentinel-2 L2A à cloudiness ≤ 20 % avec recouvrement bbox/tuile ≥ 0,02.
3. Télécharger uniquement les fenêtres utiles des COG via GDAL, avec `GDAL_HTTP_MAX_RETRY=5`, 5 tentatives fenêtrées et re-signature SAS à chaque erreur 401/403 ; aucun repli vers le téléchargement complet sans configuration explicite.
4. Calculer les statistiques NDVI sur la fenêtre, masquer les pixels nuageux via SCL, joindre sur l'année exacte et rejeter toute année tabulaire sans image ou toute image dont l'emprise locale n'est pas rattachable à un pays configuré.
5. Découper temporellement : train 2017–2021, validation 2022, test 2023–2024. Les seuils bloquants sont train ≥ 100, validation ≥ 20, test ≥ 20 et au moins 10 observations par année dans chaque partition. `scripts/check_alignment.py` rejoue ces contrôles et écrit `reports/check_alignment.json`.
6. Vérifier l'absence de doublons de clé, l'ordre strict train < validation < test, l'absence d'années présentes mais non configurées et le nombre de NaN/Infinis. Ne positionner `training.scientific_data_approved: true` qu'après succès effectif de ces étapes.
7. Fixer la sélection sur validation, garder le test verrouillé et entraîner 4 variantes × 3 graines (42, 43, 44) avant toute comparaison. Les métriques et le test de Wilcoxon apparié sont agrégés par `src/evaluation/aggregate.py`.
8. Optimiser les 4 variantes avec `make optimize` (TPE + MedianPruner, budget comparable de 30 essais / 900 s **par variante**, 6 hyperparamètres par essai, validation uniquement, MLflow) et vérifier la robustesse multi-graines et modalités manquantes sur validation ; `selected_fusion` reste candidat de référence tant que la promotion n'est pas explicite.
9. Exécuter DVC/CI, archiver checkpoints, résumés, graphes et rapport, puis archiver le commit et le tag `task4`.

Commandes du protocole :

```powershell
$venv = (Resolve-Path ".\venv\Scripts").Path
$env:PATH = "$venv;$env:PATH"
dvc repro ingest tabular preprocess validate align intermodal split
python scripts/check_alignment.py --config configs/params.yaml --out reports/check_alignment.json
# après validation des seuils ci-dessus :
# modifier training.scientific_data_approved: true dans configs/params.yaml ; git add configs/params.yaml
dvc repro train evaluate
python -m src.evaluation.aggregate --summary reports/evaluation_summary.json --out-json reports/partie_e_summary.json --out-md reports/partie_e_table.md
python src/demo.py --summary reports/evaluation_summary.json --table reports/partie_e_table.md --model selected_fusion --seed 42
```

En l'absence de ces validations effectives, baselines, fusion, métriques agricoles et comparaison de méthodes ne sont pas évaluées scientifiquement.
