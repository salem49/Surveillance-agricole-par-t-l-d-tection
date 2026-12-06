# Projet multimodal — rendement agricole

Pipeline de données pour la prédiction du rendement agricole à partir de deux modalités :

- **image** : Sentinel-2 L2A (NDVI masqué par les nuages) ;
- **tabulaire** : rendement FAOSTAT, pluviométrie et température (Banque mondiale), pesticides (FAOSTAT).

Ce dépôt met en œuvre la **Tâche 3** : automatisation DataOps du pipeline et étude de la fusion multimodale.

## Démarrage rapide

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

python scripts/make_sample_data.py
python -m src.pipeline --config configs/params.sample.yaml --offline
python -m pytest -q
```

Sous Windows, le venv existant peut être réutilisé :

```bash
Copernicus/venv/Scripts/python.exe -m src.pipeline --config configs/params.sample.yaml --offline
```

## Commandes principales

| Commande | Effet |
|---|---|
| `make pipeline` | Pipeline complet sur les données réelles |
| `make sample` | Pipeline complet sur l'échantillon de test (hors-ligne) |
| `make test` | Tests unitaires et de données |
| `make lint` | Vérification syntaxique |
| `python -m src.pipeline --steps ingest,tabular` | Exécution ciblée d'étapes |
| `dvc repro` | Orchestration DVC (après `pip install dvc`) |

Une seule commande reconstruit les données préparées : `make pipeline` (ou `python -m src.pipeline`).

Paramètres d'ingestion (`configs/params.yaml`) :

```yaml
ingest:
  mode: windowed   # windowed : seule la fenêtre du bbox est lue ; full : tuiles entières
  workers: 3       # téléchargements simultanés (tuile × bande)
  min_overlap: 0.02  # recouvrement minimal bbox/tuile pour retenir une scène
```

## Structure

```
configs/            # params.yaml (profil réel) et params.sample.yaml (test)
data/
  raw/              # brut, immuable : sentinel/ (GeoTIFF) et tabular/ (CSV)
  interim/          # tabular.csv normalisé, ndvi/ (NDVI + statistiques)
  processed/        # dataset.csv aligné, train/val/test.csv
src/
  ingestion/        # image.py (STAC), tabular.py (normalisation)
  validation/       # contrôles qualité bloquants
  preprocessing/    # NDVI, masque SCL, statistiques
  alignment/        # jointure inter-modalités, découpage temporel
  fusion/           # prototype de passe avant, sans entraînement
  reporting/        # fiche de données + rapport qualité HTML
  pipeline.py       # orchestration en une commande
tests/              # tests unitaires, de données et de fuite
scripts/            # génération du jeu d'échantillon
dvc.yaml            # déclaration des étapes et dépendances
Makefile            # raccourcis
.github/workflows/  # intégration continue
```

## Profils de configuration

- `configs/params.yaml` : données réelles (Tunis, 2023 ; tableau 1990–2013).
- `configs/params.sample.yaml` : fixtures synthétiques de 6 scènes et 6 lignes, utilisées uniquement pour des tests techniques. Elles ne valident aucune hypothèse scientifique et ne constituent pas des données agricoles réelles.

Les chemins, seuils et options supportés sont contrôlés au chargement des profils YAML.

## Étapes du pipeline

```
ingest → preprocess ─┐
                     ├→ validate → align → intermodal → split → fusion → train → evaluate → report
tabular ─────────────┘
```

L'orchestrateur Python appelle les étapes selon `ALL_STEPS`; DVC détermine leur exécution selon les dépendances déclarées dans `dvc.yaml`. Le DAG contient onze étapes, dont les nouveaux stages `train` et `evaluate`.

1. **ingest** : recherche STAC (Sentinel-2 L2A), déduplication des versions de traitement d'une même `(tuile MGRS, date)`, choix d'une date commune aux tuiles couvrant la `bbox`, puis téléchargement de la seule fenêtre utile des COG (mode `windowed`) en parallèle — repli automatique sur le téléchargement complet reprenable (HTTP Range) si besoin. Fichiers déjà présents sautés, renommage atomique via `.part`.
2. **tabular** : normalisation des CSV, filtrage `Element = Yield`, restriction à 1990–2013 (période où pluie/température/pesticides existent), suppression des lignes incomplètes, jointure sur `(Area, Year)`.
3. **preprocess** : offset L2A, masquage des nuages/ombres (SCL), exclusion de l'eau et des zones sombres, recadrage sur l'emprise `bbox` (la tuile entière est couverte à ~87 % par la mer), NDVI calculé par bandes de 1024 lignes (empreinte mémoire maîtrisée), statistiques (moyenne, médiane, p10, p90, écart-type, fraction > 0,4, taux de nuages, part exclue, grille spatiale).
4. **validate** : schéma, doublons, valeurs manquantes, dimensions et projection des images, plage du NDVI, taux de pixels masqués. Un échec arrête le pipeline.
5. **align** : jointure stricte sur `(Area, Year)` ; rapport de couverture dans `reports/coverage.json`.
6. **intermodal** : chaque ligne doit porter ses deux modalités, sans valeur non numérique.
7. **split** : années affectées explicitement (train 1990–2009, validation 2010–2011, test 2012–2013 dans le profil réel). Une année disponible mais non configurée, des périodes qui se chevauchent ou un ordre invalide bloquent le découpage. Une année configurée sans observation est signalée dans `missing_configured_years` sans créer de ligne ; le split continue tant que chaque partition contient des observations réelles. Une partition entièrement vide reste bloquante. Aucune taille minimale scientifique par partition n'est définie.
8. **fusion** : vérification technique de passe avant sur les fixtures de démonstration. Les poids sont aléatoires ; aucun entraînement, baseline entraînée ni résultat expérimental n'est produit.
9. **train** : quatre modèles indépendants; entraînement réel protégé par l'approbation scientifique et le contrôle intermodal. Le profil sample n'est autorisé qu'en smoke test explicite.
10. **evaluate** : métriques sur le test verrouillé, avec ablations de modalités pour la fusion à encodeurs séparés.
11. **report** : fiche de données Markdown et rapport de qualité HTML.

## Prototype de fusion de la Tâche 3

Le code contient un **prototype technique implémenté** de concaténation précoce au niveau des caractéristiques. Il n'est pas un modèle entraîné :

```
x = [x_image ; x_tabulaire]
h = ReLU(W1 · x + b1)
y_hat = W2 · h + b2
```

- **Implémenté** : extraction fixe de sept statistiques d'image (`ndvi_mean`, `ndvi_median`, `ndvi_p10`, `ndvi_p90`, `ndvi_std`, `frac_ndvi_gt`, `masked_ratio`) et préparation de trois variables tabulaires (`rain_mm`, `pesticides_t`, `avg_temp`) ; concaténation précoce ; passe avant NumPy 10 → 16 → 1 avec poids aléatoires reproductibles ; contrôles de formes et refus des entrées non finies. Pour cette vérification technique uniquement, les scalers sont ajustés sur le fichier train puis appliqués au fichier test ; aucun scaler n'est sauvegardé.
- Les masques facultatifs du prototype mettent une modalité entière à zéro, ligne par ligne. Ils ne sont ni appris ni indicateurs d'attention ; la modalité absente n'est pas représentée par un mécanisme entraîné.
- **Non implémenté** : entraînement, rétropropagation, apprentissage ou sauvegarde de poids/scaler, encodeur image appris, modèles unimodaux entraînés, baselines indépendantes, fusion tardive évaluée, métriques calculées sur des prédictions et évaluation agricole.
- Baselines **proposées pour une future expérience** : (1) image seule avec un modèle entraînable sur les caractéristiques/raster image, (2) tabulaire seule avec un modèle entraînable sur les variables tabulaires, (3) fusion entraînable exploitant les deux modalités sur exactement les mêmes observations. Elles devront être évaluées avec le même découpage; aucune n'est implémentée aujourd'hui.
- Les fonctions MAE, RMSE et R² sont implémentées et testées sur des vecteurs contrôlés, mais ne sont pas exécutées sur les sorties aléatoires du prototype. MAE et RMSE sont dans l'unité de la cible ; R² est sans unité et retourne `None` si la cible est constante. Aucune métrique de modèle n'est disponible.

Pour des valeurs réelles `yᵢ` et prédites `ŷᵢ` sur `n` observations, les fonctions codent `MAE = (1/n) Σ |yᵢ − ŷᵢ|`, `RMSE = sqrt((1/n) Σ (yᵢ − ŷᵢ)²)` et `R² = 1 − Σ (yᵢ − ŷᵢ)² / Σ (yᵢ − ȳ)²`. Si le dénominateur de R² est nul, son résultat est `None` (non défini).

L'architecture de réseau reste un prototype et son utilisation scientifique reste une proposition. Aucun jeu multimodal réel n'est disponible : les périodes (2023 contre 1990–2013), la couverture locale autour de Tunis et les rendements nationaux par culture ne sont pas compatibles. Aucune performance de modèle ne peut être rapportée.

Une expérimentation réelle exigera au minimum des rendements et variables explicatives partageant des années et une granularité spatiale avec les images ; une définition justifiée de l'unité d'observation et de la culture cible ; des images réelles validées avec B04/B08/SCL, CRS, résolution et masque qualité cohérents ; une règle de jointure validée scientifiquement ; puis des partitions temporelles fixées avant entraînement. Le scaler et tout autre prétraitement devront être ajustés sur train seulement. Les modèles image seule, tabulaire seul et fusion devront être des modèles entraînables séparés, évalués sur les mêmes observations compatibles. Les métriques resteront en unités de rendement et seront calculées une seule fois sur test verrouillé.

## Échec contrôlé attendu sur les données réelles

Les sources brutes réelles ne sont pas présentes dans le dépôt. Si elles sont fournies, l'alignement doit rester bloquant : les périodes n'ont aucun recouvrement (images configurées en 2023, table jusqu'en 2013). En outre, l'image correspond à une emprise locale (`Tunis_bbox`) et la cible à des rendements nationaux par culture. Les caractéristiques de cette emprise ne doivent pas être copiées sur plusieurs cultures. Aucun résultat expérimental n'est établi.

Pour produire un jeu aligné, deux options :

1. retélécharger FAOSTAT/Banque mondiale jusqu'à 2023 ;
2. collecter des images sur la période 1990–2013 (Landsat, Sentinel-2 n'existant qu'à partir de 2015).

## Tâche 4 — état de l'implémentation

Le profil réel prévoit trois graines (42, 43, 44); aucune expérience réelle n'a été exécutée.

Les modules `src/training/` et `src/evaluation/` ajoutent des modèles entraînables image seule, tabulaire seul, concaténation directe et encodeurs séparés avec fusion latente. Le Dataset CSV porte chaque modalité, sa présence, la cible et la clé de l'observation. Les scalers sont ajustés uniquement sur train. L'entraînement sélectionne le checkpoint par MAE de validation et l'évaluation calcule MAE, RMSE et R² sur le test configuré. MLflow enregistre la configuration utile, les empreintes SHA-256, le commit, les courbes et les artefacts. Les étapes `train` et `evaluate` sont déclarées dans le DAG DVC ; le graphe demeure statiquement vérifié et le CLI DVC n'est pas attesté comme exécuté.

**État scientifique : aucun modèle n'a été entraîné ni évalué sur des données agricoles réelles.** `training.scientific_data_approved` vaut `false`. Le smoke test exige explicitement `--smoke-test-only` et le seul profil `configs/params.sample.yaml`; ses sorties portent `synthetic_test_only=true` et `scientific_evaluation=false`. Les nombres qu'il produit ne sont pas des résultats scientifiques. Les sources du dépôt ne couvrent pas des périodes communes et n'établissent pas une unité géographique ou culturale compatible entre images et rendement. Voir [l'architecture Tâche 4](docs/tache4_architecture.md) pour le protocole et les limites.

## Versionnement des données (DVC)

Le dépôt déclare un pipeline DVC, mais aucun stockage distant ni suivi DVC des données n'est actuellement configuré. Un membre de l'équipe ne peut donc pas encore récupérer les données avec `dvc pull`. Après avoir choisi un stockage partagé et obtenu les accès nécessaires, installer DVC (ne commiter aucun secret) :

```powershell
python -m pip install dvc
```

Après avoir choisi un stockage partagé, initialiser DVC et configurer son adresse réelle :

```powershell
dvc init
dvc remote add -d storage <URL_ou_chemin_autorisé>
```

Après avoir placé les sources de données autorisées dans `data/raw/`, les suivre et téléverser les objets :

```powershell
dvc add data/raw
git add .dvc .dvcignore data/raw.dvc
dvc push
```

Ces commandes documentent les étapes requises ; aucun remote ni jeu brut DVC n'est configuré ou vérifié dans ce dépôt. Les identifiants doivent être fournis par l'équipe et conservés hors de Git.

Pour exécuter le pipeline déclaré dans `dvc.yaml` :

```powershell
dvc repro
```

Attention : les commandes de `dvc.yaml` utilisent `configs/params.yaml`, donc le profil réel. `dvc repro` ne peut pas être reproduit sans les données brutes suivies ; l'alignement réel doit rester bloquant. Pour la vérification technique hors-ligne sur fixtures synthétiques exclusivement destinées aux tests, utilisez :

```powershell
python scripts/make_sample_data.py
python -m src.pipeline --config configs/params.sample.yaml --offline
```

Le graphe déclare onze étapes Python, dont `intermodal`, `train` et `evaluate`, avec des dépendances et sorties distinctes. Les étapes DVC écrivent des manifestes techniques déterministes. La récupération distante reste non vérifiée tant qu'un remote réel n'a pas été configuré et testé.

## Intégration continue

`.github/workflows/ci.yml` exécute à chaque push : installation, validation des configurations, lint, compilation, génération explicite des fixtures synthétiques, tests techniques puis pipeline hors-ligne sur cet échantillon avec `--smoke-test-only`. Ce workflow ne valide pas la faisabilité scientifique ni un pipeline sur données réelles.

## Traçabilité

- Logs par étape (horodatés).
- `reports/pipeline_stats.json` : statistiques de chaque étape.
- `manifests/<run_id>.json` : configuration, SHA-256 complets des entrées, versions de l'environnement, commit Git, statut, erreurs.
- `reports/data_card.md` : sources, licences, volumes, biais, prétraitements.
- `reports/quality_report.html` : rapport de qualité lisible.

## Limites connues

- Une seule tuile (Tunis) → un seul pays, pas de généralisation spatiale.
- NDVI agrégé sur l'emprise `bbox` (environ 13 % de terre, le reste étant la mer, exclue du calcul) alors que le rendement est national.
- Jeu tabulaire réduit aux observations complètes (13 130 lignes sur 101 pays), afin d'éviter toute imputation non justifiée.
- Aucun recouvrement temporel actuel (2023 vs 1990–2013).
- `eo:cloud_cover` filtre la scène entière, pas la parcelle ; le masque `SCL` corrige localement.

## Livraison Git

```bash
git init
git add .
git commit -m "Tâche 3 : pipeline DataOps et étude de fusion"
git tag task3
git push origin main --tags
```
