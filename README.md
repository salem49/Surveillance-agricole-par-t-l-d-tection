# Projet multimodal — rendement agricole (Tâches 3, 4 et 5)

Pipeline reproductible et expérimentation multimodale pour la prédiction du rendement annuel du blé (`yield_hg_ha`, `Item = Wheat`) à partir de deux modalités :

- **Image** : **Landsat Collection 2 Level-2** (`landsat-c2-l2` via le catalogue STAC Planetary Computer, plateformes `landsat-8` / `landsat-9`, assets `red`, `nir08`, `qa_pixel` enregistrés localement sous `data/raw/landsat/` avec les suffixes internes `B04`, `B08`, `SCL` pour compatibilité pipeline).
- **Tabulaire** : rendements nationaux du blé (`data/raw/tabular/wheat_yields.csv`, source Our World in Data / FAOSTAT, en `hg/ha`) et variables agro-climatiques saisonnières (`data/raw/tabular/nasa_power.csv`, source NASA POWER : `rain_mm`, `avg_temp`, `soil_wetness`, `solar_rad` sur la fenêtre `03-01/06-30`).

> **Note de transparence (source image)** : dans le profil réel [configs/params.yaml](configs/params.yaml), l'imagerie active est **Landsat C2 L2** (`stac.source: landsat`, `paths.raw_images: data/raw/landsat`, 600 GeoTIFF vérifiés sur disque). `configs/params.sample.yaml` conserve `sentinel-2-l2a` uniquement pour les fixtures synthétiques de CI/tests. Certaines chaînes textuelles héritées dans `configs/params.yaml` (`alignment.spatial_note`) et `src/reporting/data_card.py` (`reports/data_card.md`) mentionnent encore « Sentinel-2 L2A » bien que les données ingérées soient Landsat.

---

## Données réelles, période et pays couverts

- **Période** : **2017–2024** (saison `03-01/06-30`, 8 années).
- **20 pays** (emprises régionales de `±0,06°` autour des coordonnées NASA POWER dans `configs/params.yaml`) :
  `Algeria`, `Austria`, `Bulgaria`, `Czechia`, `Denmark`, `Egypt`, `France`, `Germany`, `Greece`, `Hungary`, `Italy`, `Morocco`, `Poland`, `Romania`, `Serbia`, `Spain`, `Tunisia`, `Turkey`, `Ukraine`, `United Kingdom`.
- **Volume aligné** : **160 observations** (`20 pays × 8 ans`, 0 doublon, 0 valeur manquante).
- **Découpage temporel strict** (`split.strategy: temporal`) :
  - `train` : **2017–2021** → **100** observations (`20/an`)
  - `val` : **2022** → **20** observations (`20/an`)
  - `test` (verrouillé) : **2023–2024** → **40** observations (`20/an`)

---

## Démarrage rapide (environnement et smoke test hors-ligne)

```bash
python -m venv venv
venv\Scripts\activate          # Windows (ou source venv/bin/activate sous Linux)
pip install -r requirements.txt

python scripts/make_sample_data.py
python -m src.pipeline --config configs/params.sample.yaml --offline --smoke-test-only
python -m pytest -q
```

---

## Ordre réel des commandes (socle DataOps + Tâche 5, Parties A à F)

### 0. Socle DataOps et entraînement / évaluation de référence (Tâche 3 → Tâche 4)

```bash
# 1. Ingestion, prétraitement, validation, alignement, contrôle intermodal et split
dvc repro ingest tabular preprocess validate align intermodal split
# (ou tout le pipeline de données : make pipeline)

# 2. Vérification autonome des seuils (train ≥ 100, val ≥ 20, test ≥ 20, ≥ 10/an)
make check-alignment
# -> reports/check_alignment.json

# 3. Entraînement (4 variantes × 3 graines : 42, 43, 44) et évaluation sur test verrouillé
#    (nécessite training.scientific_data_approved: true dans configs/params.yaml)
make train
# -> dvc repro train evaluate -> reports/evaluation_summary.json, reports/predictions_individual.csv, reports/metrics.json
```

### 1. Parties A à F de la Tâche 5 (chaîne optimisée : `make task5`)

La cible `make task5` exécute la chaîne complète basée sur les hyperparamètres optimisés (HPO) et 5 graines (`42..46`), en isolant ses sorties aval dans `reports/tuned_eval/` sans écraser les anciens rapports des configurations par défaut (`reports/`) :

| Étape | Commande | Script / Module | Sorties principales |
|---|---|---|---|
| **Partie B** — Optimisation Optuna (TPE + MedianPruner, validation seule) | `make optimize` | `python -m src.training.optimize` | `reports/optimization_summary.json`, `reports/optimization_trials.csv` |
| **Partie B (analyse)** — Stabilité 5 graines, fANOVA, historique & sensibilité | `make analyze-optimization` | `python -m src.training.optimize_analysis` | `reports/optimization_analysis.{json,md}` |
| **Parties A (1–4)** — Réentraînement HPO (4 variantes × 5 graines), test verrouillé, IC95 % & Wilcoxon Holm | `make tuned-eval` | `python -m src.evaluation.tuned_eval --mode train-eval` | `reports/tuned_eval/{evaluation_summary,partie_e_summary}.json`, `reports/tuned_eval/partie_e_table.md` |
| **Partie C** — Études d'ablation (1 changement à la fois, 5 graines) | `make ablation` | `python -m src.ablation` | `reports/ablation_runs.csv`, `reports/ablation_summary.json`, `reports/ablation_{table,analysis}.md` |
| **Parties A (5), D, E, F** — Erreurs, robustesse, XAI & sélection finale / Model Card | `make tuned-downstream` | `python -m src.evaluation.tuned_eval --mode downstream` | `reports/tuned_eval/{error_analysis,robustness_report,xai_report,model_card}.md`, `reports/tuned_eval/final_model_selection.json`, modèle MLflow `rendement-agricole-multimodal-tuned-final` |

Raccourci unique pour rejouer toute la chaîne optimisée Tâche 5 dans cet ordre :

```bash
make task5
# Équivaut à : make optimize analyze-optimization tuned-eval ablation tuned-downstream
```

Les cibles héritées sur les **configurations par défaut** (3 graines `42, 43, 44`, sorties dans `reports/`) restent disponibles individuellement : `make aggregate`, `make error-analysis`, `make robustness`, `make xai`, `make select-model`. Autres cibles : `make test` (`pytest -q`), `make lint` (`ruff check src tests scripts --select E,F --ignore E501`), `make demo`, `make matrix`.

---

## Résultats principaux — chaîne optimisée (`reports/tuned_eval/`, 5 graines `42–46`)

### Partie A — Protocole d'évaluation (configs HPO figées sur validation, test `n=40`, 5 graines)

Bootstrap par grappes `region` (20 régions, 10 000 rééchantillonnages) et Wilcoxon apparié par observation avec correction de Holm sur les 6 paires (`reports/tuned_eval/partie_e_table.md`) :

| Modèle | MAE test (moy ± é.-t., IC95 %) | RMSE | R² | p Holm vs `selected_fusion` |
|---|---|---|---|---|
| `image_only` | 11 534.3 ± 428.9 [8 710.8, 14 610.1] | 14 303.3 | 0.460 | 0.2367 (non sig.) |
| `tabular_only` | 9 835.7 ± 487.4 [8 062.6, 11 606.7] | 11 477.4 | 0.651 | 0.6934 (non sig., `p brut = 0.1387`) |
| `simple_fusion` | 9 146.2 ± 385.8 [7 457.2, 10 888.4] | 11 251.6 | 0.666 | 0.6934 (non sig., `p brut = 0.2163`) |
| `selected_fusion` | **8 573.1 ± 598.4** [7 052.4, 10 087.4] | **10 329.1** | **0.717** | — |

- **Analyse d'erreurs (`reports/tuned_eval/error_analysis.md`)** : MAE d'ensemble (moyenne des 5 graines de `selected_fusion`) **8 181.0 hg/ha** (médiane 7 454.0, P90 16 680.7, biais `+2 919.3`) ; `selected_fusion` bat les deux unimodaux sur **37.5 %** des cas. Erreur en Méditerranée / Afrique du Nord = `7 613.4` (`n=16`) vs Europe tempérée / continentale = `8 559.3` (`n=24`). Aucune corrélation monotone significative avec `masked_ratio` (ρ = +0.059) ou le désaccord inter-modal (ρ = +0.079).

### Partie B — Optimisation Optuna (TPE + MedianPruner, validation seule `n=20`)

Budget comparable par variante : **30 essais** (≤ 900 s, ≤ 80 époques, 6 hyperparamètres). Résultats sur 5 graines en validation (`reports/optimization_analysis.md`) :

- **`tabular_only` obtient la meilleure MAE sur validation** : **9 013.1 ± 444.2** (meilleur essai #26 : `8 249.4`), devant `selected_fusion` (**10 114.2 ± 744.1**, essai #16 : `9 702.3`), `simple_fusion` (**11 245.3 ± 644.2**, essai #29 : `9 767.2`) et `image_only` (**16 220.3 ± 325.3**, essai #26 : `15 790.0`).
- **Paramètre le plus influent (fANOVA)** : `learning_rate` (importance moyenne **0.555**), suivi de `weight_decay` (0.118), `dropout` (0.112) et `modality_dropout` (0.095).

### Partie C — Études d'ablation (5 graines `42–46`, base `selected_fusion` HPO)

Mesures extraites de `reports/ablation_table.md` et `reports/ablation_analysis.md` :

- **Sur validation (critère de sélection)** : le retrait du tabulaire (`no_tabular`) dégrade fortement (`16 325.8` vs `10 114.2`, `+6 211.7`), tout comme `concat_instead_of_selected` (`+1 863.4`), `late_fusion` (`+1 405.0`), `frozen_encoders` (`+836.1`) et `no_missing_embeddings` (`+263.3`). En revanche, `no_modality_dropout` (`-801.9`) et `no_image` (`-101.7`) ne dégradent pas la validation.
- **Sur test verrouillé (descriptif post hoc)** : `full` = **8 573.1 ± 598.4**, `no_tabular` = `11 779.8 ± 301.8` (`+37.4 %`), `no_image` = `9 161.7 ± 434.3` (`+6.9 %`), `late_fusion` = `8 167.9 ± 231.4` (`-4.7 %`). Avec 5 graines, le Wilcoxon bilatéral a un plancher à **0.0625** (`2/2⁵`), donc aucune différence n'est statistiquement significative à α = 0.05.

### Partie D — Robustesse (`reports/tuned_eval/robustness_report.md`)

- **Modalités manquantes (100 % absent)** : sans image, `tabular_only` reste à **9 835.7** et `selected_fusion` à **9 709.2** (vs `simple_fusion` 10 103.5, `image_only` 16 805.5) ; sans tabulaire, `tabular_only` chute à **16 955.5** tandis que `simple_fusion` (**12 639.8**) et `selected_fusion` (**13 721.2**) amortissent la perte grâce à l'image.
- **Bruit et corruptions** : sous bruit gaussien tabulaire σ = 1.0, `tabular_only` passe à `15 765.7` contre `13 367.0` pour `selected_fusion` ; sous 75 % d'outliers ±4σ tabulaire, `selected_fusion` atteint `18 729.1` vs `21 566.5` pour `tabular_only` ; sous occlusion image à 75 %, `selected_fusion` passe à `11 000.0` (vs `image_only` `16 271.5`).
- **Incohérence inter-modalités (100 %)** : `selected_fusion` suit la modalité tabulaire dans **80.0 %** des paires permutées (vs **72.5 %** pour `simple_fusion`).
- **Décalage de distribution** : en 2023 (`n=20`), `selected_fusion` = `9 227.8` vs `tabular_only` = `10 667.6` ; en 2024 (`n=20`), `selected_fusion` = `7 918.4` vs `tabular_only` = `9 003.7`. En climat tempéré (`avg_temp ≤ 13.8°C`), `selected_fusion` = `7 586.4` vs `tabular_only` = `11 032.3` ; en climat chaud (`> 13.8°C`), `tabular_only` = `8 753.1` vs `selected_fusion` = `9 465.8`.

### Partie E — Explicabilité XAI (`reports/tuned_eval/xai_report.md`)

- **Shapley au niveau des modalités** (`selected_fusion` HPO, graine 42, stabilité sur `42..46`) : **Tabulaire = 74.8 %** (12 552.9 hg/ha) et **Image = 25.2 %** (4 231.8 hg/ha).
- **Analyse des interactions (EMAP sur 1 600 paires)** : **95.3 %** de variance additive et **4.7 %** d'interaction croisée (`MAE` originale `8 033.6` vs EMAP additive `8 027.3`).
- **Variables intra-modalités dominantes (ExactSHAP / IG / Permutation)** : `solar_rad` (`11 452.7` ExactSHAP), `soil_wetness` (`4 000.4`), `avg_temp` (`2 240.4`), `ndvi_p10` (`2 156.2`), `rain_mm` (`2 016.1`). Erreur moyenne de complétude IG : `155.1 hg/ha`.
- **Évaluation des explications** : fidélité vérifiée en suppression (`+4 112.2` IG, `+3 622.5` ExactSHAP vs aléatoire) et insertion (`+3 712.1` / `+3 750.9`) ; sanity check par randomisation des poids : `head_only` donne Spearman ρ = `+0.199` (cosinus `+0.320`), et **`full_model` chute à ρ = `-0.136` (cosinus `-0.293`)**.

### Partie F — Sélection finale, compression et Model Card (`reports/tuned_eval/model_card.md`)

Critères et poids inchangés (`55 % MAE val + 35 % robustesse val manquante + 5 % latence p95 + 5 % complexité`, sélection sur **validation seule**) :

- **Modèle final retenu** : **`tabular_only`** (graine `43`, `hidden=64`, score de coût multicritère sur validation = **0.585**, devant `selected_fusion` **0.632**, `simple_fusion` **0.666** et `image_only` **0.904**) : **385 paramètres**, state_dict **3.8 Ko**, latence CPU batch=1 **p50 = 0.128 ms / p95 = 0.181 ms** (`val_mae = 9 013.1 ± 444.2`, `test_mae = 9 835.7 ± 487.4`, `R² = 0.651`).
- **Compression (`seed_43`, FP32 `MAE = 9 460.4`)** : quantification dynamique INT8 (`MAE = 9 478.8`, Δ = `+18.4`, p95 = `1.514 ms`) ; élagage L1 à 30 % (`MAE = 9 675.4`, Δ = `+215.0`, sparsité `30.0 %`).
- **Registre MLflow & Model Card** : enregistré localement dans `sqlite:///mlflow.db` sous **`rendement-agricole-multimodal-tuned-final`** (run `64d01ef81b9e4e58b2e08d37fc241681`, `models:/m-118aa3ea0c4a4bb9b9a94cb4abdee01e`) ; fiche complète dans `reports/tuned_eval/model_card.md`.

---

## Anciens résultats — configurations par défaut (`reports/`, 3 graines `42, 43, 44`)

Conservés dans `reports/` sans écrasement pour traçabilité des expériences pré-HPO (`hidden=16`, `latent_dim=16`, `dropout=0.1`, `lr=0.001`, `batch_size=64`, `epochs=100`) :
- **Partie A (`reports/partie_e_table.md`)** : `selected_fusion` (`8 290.6 ± 312.5`, `R² = 0.728`) devançait `simple_fusion` (`9 588.8 ± 513.0`), `tabular_only` (`10 788.0 ± 345.5`, `p Holm = 0.0232` vs `selected_fusion`) et `image_only` (`11 819.8 ± 78.4`).
- **Analyse d'erreurs / Robustesse / XAI (`reports/`)** : MAE ensemble `8 042.5`, Image Shapley `33.9 %` / Tabulaire `66.1 %`, EMAP additive `99.5 %`, mais sanity check XAI `full_model` limité à ρ = `+0.572` (cosinus `+0.550`).
- **Sélection (`reports/final_model_selection.json`)** : `selected_fusion` (graine `44`, score validation `0.684` devant `tabular_only` `0.720`, `simple_fusion` `0.751`, `image_only` `0.901`), enregistré sous `rendement-agricole-multimodal-final` (run `aba3cb3a1928477c9631b70e9d76c580`).

---

## Limites connues et éléments non vérifiables / à signaler

- **Taille réduite de validation (`n=20`) et de test (`n=40`)** : la validation ne porte que sur une seule année (`2022`, 20 pays) et le test sur deux années (`2023–2024`, 40 lignes), ce qui rend les classements sensibles au découpage annuel et limite la puissance statistique (plancher Wilcoxon bilatéral à `0.0625` pour 5 graines en ablation ; sur les 5 graines tunées en `n=40`, aucun écart pairwise corrigé de Holm n'est significatif : `selected_fusion` vs `tabular_only` `p Holm = 0.6934`, vs `simple_fusion` `p Holm = 0.6934`).
- **Tabulaire seul retenu sur validation après HPO** : en validation (`n=20`, 5 graines), `tabular_only` (`9 013.1`, coût `0.585`) devance `selected_fusion` (`10 114.2`, coût `0.632`), et l'ablation `no_image` (`10 012.5`) ne dégrade pas la validation par rapport à `full` (`10 114.2`). Sur le test (`n=40`), `selected_fusion` garde une MAE moyenne plus basse (`8 573.1` vs `9 835.7`) et résiste mieux à l'absence ou la corruption de la modalité tabulaire, mais sans significativité statistique.
- **Un seul taux d'apprentissage (`learning_rate`) optimisé** : Optuna ajuste un `training.learning_rate` unique partagé entre les encodeurs et la tête de fusion (pas de recherche séparée `lr_enc` / `lr_fus`), et les bornes supérieures de `hidden` (3/3), `latent_dim` (1/1) et `batch_size` (3/4) ont été atteintes.
- **Sanity check XAI** : sur le modèle optimisé (`latent_dim=32`), la randomisation complète (`full_model`) atteint Spearman ρ = `-0.136` (cosinus `-0.293`), levant le biais résiduel `+0.572` observé sur la config par défaut (`latent_dim=16`), mais `head_only` garde ρ = `+0.199` (cosinus `+0.320`).
- **Comportement quasi additif et décalage spatial** : l'EMAP montre **95.3 %** de variance additive (4.7 % d'interaction sur la config HPO ; 99.5 % sur la config par défaut) et la cible nationale OWID est associée à une emprise locale `±0,06°` sans masque cultural spécifique au blé.
- **Éléments non vérifiés / non présents dans le dépôt à signaler** :
  - **Rapport PDF Tâche 5** : aucun fichier `docs/rapport_technique_tache5.*` ni `output/pdf/rapport_technique_tache5.pdf` n'existe à ce jour (seuls les rapports Tâche 3 et Tâche 4 sont dans `docs/` et `output/pdf/`).
  - **Stockage DVC distant & reproductibilité sur clone nu** : aucun remote DVC n'est configuré (`.dvc/config` est vide) et `data/`, `reports/`, `mlruns/`, `mlflow.db` sont ignorés dans `.gitignore` ; la reproduction complète des résultats exige les données locales ou une ré-ingestion complète.
  - **Tag `task5`** : non créé dans Git à ce stade.

---

## Démonstration (soutenance 5–10 minutes)

La commande `make demo` exécute [src/demo.py](src/demo.py) sur la chaîne optimisée (`reports/tuned_eval/`) et affiche successivement les prédictions sur le test verrouillé du modèle retenu, le tableau statistique de la Partie A, le résumé Optuna (validation), les extraits de robustesse, d'explicabilité XAI et la Model Card :

```powershell
# 1. Démonstration CLI sur la chaîne optimisée (prédictions test + résumés Tâche 5)
make demo
# (ou : python src/demo.py --summary reports/tuned_eval/evaluation_summary.json --table reports/tuned_eval/partie_e_table.md --reports-dir reports/tuned_eval --rows 5)

# 2. Interface MLflow pour inspecter Optuna, tuned-eval et les modèles enregistrés
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Supports visuels générés pour la présentation : `reports/tuned_eval/figures/error_analysis.png`, `reports/tuned_eval/figures/robustness_curves.png`, `reports/tuned_eval/figures/xai_modalities_emap.png`, `reports/tuned_eval/figures/xai_feature_importance.png`, `reports/tuned_eval/figures/xai_fidelity_sanity.png`, ainsi que `reports/tuned_eval/model_card.md`.

---

## Structure du dépôt

```
configs/            # params.yaml (profil réel Landsat + OWID/NASA POWER) et params.sample.yaml (fixtures)
data/
  raw/              # brut local : landsat/ (GeoTIFF) et tabular/ (CSV) — non suivi dans Git
  interim/          # tabular.csv normalisé, ndvi/ (NDVI + statistiques)
  processed/        # dataset.csv aligné, train.csv / val.csv / test.csv
src/
  ingestion/        # image.py (STAC Landsat/Sentinel), tabular.py (OWID + NASA POWER / legacy)
  validation/       # contrôles qualité bloquants
  preprocessing/    # NDVI, masque SCL/QA, statistiques
  alignment/        # jointure inter-modalités, découpage temporel
  fusion/           # métriques (MAE, RMSE, R²) et vérif passe avant (hérité T3)
  training/         # modèles, boucle d'entraînement, Optuna HPO (optimize.py, optimize_analysis.py)
  evaluation/       # évaluation test, aggregate.py, error_analysis.py, robustness.py, explainability.py, select_model.py
  ablation.py       # études d'ablation (5 graines)
  demo.py           # démonstration CLI Tâche 5
  reporting/        # fiche de données + rapport qualité HTML
  pipeline.py       # orchestrateur Python / DVC
tests/              # suite pytest (unitaires, contrat DVC, smoke tests A–F)
scripts/            # check_alignment.py, fetch_recent_tabular.py, make_sample_data.py, run_task4_matrix.ps1
dvc.yaml / dvc.lock # graphe DataOps, entraînement et évaluation
Makefile            # cibles pipeline, test, lint, task5, demo
.github/workflows/  # intégration continue (smoke tests)
```

---

## Intégration continue

`.github/workflows/ci.yml` exécute sur chaque push/PR : vérification YAML et du DAG DVC (`dvc dag`, `tests/test_config.py`), lint (`ruff`), compilation, `pytest -q`, pipeline hors-ligne sur `configs/params.sample.yaml` (`--smoke-test-only`), contrôle d'alignement, entraînement/évaluation smoke, optimisation/analyse Optuna smoke, agrégation statistique smoke, smoke Tâche 5 (`error_analysis`, `robustness`, `explainability`, `select_model`), contrôle des tags anti-confusion MLflow (`synthetic_test_only=true`, `scientific_evaluation=false`) et téléversement des artefacts.

---

## Historique (Tâche 3 et prototype initial — archivé)

Les éléments suivants appartiennent à l'état initial de la Tâche 3 et ne constituent plus le profil actif :
- Jeu tabulaire historique multi-cultures **1990–2013** (`yield.csv`, `rainfall.csv`, `temp.csv`, `pesticides.csv`, 13 130 lignes / 101 pays) associé à 3 scènes Sentinel-2 de **Tunis 2023** (`Tunis_bbox`), qui produisait 0 ligne alignée ; le mode `legacy` reste disponible dans `src/ingestion/tabular.py` uniquement si `tabular.source: legacy` est configuré.
- Prototype NumPy non entraîné de fusion précoce (`src/fusion/early_fusion.py`), conservé pour la vérification technique de l'étape DVC `fusion`, mais remplacé pour toute expérimentation par les architectures PyTorch entraînables dans `src/training/models.py`.

---

## Livraison Git (tag `task5`)

*(Commandes de référence uniquement — le tag `task5` n'est pas encore créé dans ce dépôt.)*

```bash
git status
git add .
git commit -m "Tâche 5 : protocole statistique, HPO, ablations, robustesse, XAI et sélection finale"
git tag task5
git push origin main --tags
```
