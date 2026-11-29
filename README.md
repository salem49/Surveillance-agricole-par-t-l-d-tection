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
  fusion/           # prototype de fusion précoce + baselines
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
- `configs/params.sample.yaml` : jeu synthétique de 6 scènes et 12 lignes, utilisé par les tests et la CI.

Aucun chemin, seuil ou paramètre n'est codé en dur : tout passe par le YAML.

## Étapes du pipeline

```
ingest → tabular → preprocess → validate → align → intermodal → split → fusion → report
```

1. **ingest** : recherche STAC (Sentinel-2 L2A), déduplication des versions de traitement d'une même `(tuile MGRS, date)`, choix d'une date commune aux tuiles couvrant la `bbox`, puis téléchargement de la seule fenêtre utile des COG (mode `windowed`) en parallèle — repli automatique sur le téléchargement complet reprenable (HTTP Range) si besoin. Fichiers déjà présents sautés, renommage atomique via `.part`.
2. **tabular** : normalisation des CSV, filtrage `Element = Yield`, restriction à 1990–2013 (période où pluie/température/pesticides existent), suppression des lignes incomplètes, jointure sur `(Area, Year)`.
3. **preprocess** : offset L2A, masquage des nuages/ombres (SCL), exclusion de l'eau et des zones sombres, recadrage sur l'emprise `bbox` (la tuile entière est couverte à ~87 % par la mer), NDVI calculé par bandes de 1024 lignes (empreinte mémoire maîtrisée), statistiques (moyenne, médiane, p10, p90, écart-type, fraction > 0,4, taux de nuages, part exclue, grille spatiale).
4. **validate** : schéma, doublons, valeurs manquantes, dimensions et projection des images, plage du NDVI, taux de pixels masqués. Un échec arrête le pipeline.
5. **align** : jointure stricte sur `(Area, Year)` ; rapport de couverture dans `reports/coverage.json`.
6. **intermodal** : chaque ligne doit porter ses deux modalités, sans valeur non numérique.
7. **split** : découpage temporel (validation 2010–2011, test 2012–2013), contrôle d'absence de fuite.
8. **fusion** : prototype de fusion précoce et baselines unimodales, vérification des dimensions sur un batch réel.
9. **report** : fiche de données Markdown et rapport de qualité HTML.

## Fusion retenue

Fusion **précoce au niveau des caractéristiques** :

```
x = [x_image ; x_tabulaire]
h = ReLU(W1 · x + b1)
y_hat = W2 · h + b2
```

- `x_image` : NDVI moyen, médiane, p10, p90, écart-type, fraction > 0,4, taux de masquage.
- `x_tabulaire` : pluie, pesticides, température.
- Modalité manquante : colonnes mises à zéro (le biais joue le rôle de jeton absent).
- Baselines : image seule, tableau seul, fusion tardive (moyenne des deux).

Justification : peu d'images disponibles, granularité pays-année, besoin d'interprétabilité. Une fusion intermédiaire (encodeurs séparés) est prévue lorsque le volume d'images augmentera.

## Échec contrôlé attendu sur les données réelles

Le pipeline réel s'arrête à l'étape **align** : les images sont de 2023 et le tableau s'arrête en 2013, donc **aucune ligne ne peut être jointe**. C'est un comportement volontaire, utile pour la démonstration « échec contrôlé d'un test de qualité ».

Pour produire un jeu aligné, deux options :

1. retélécharger FAOSTAT/Banque mondiale jusqu'à 2023 ;
2. collecter des images sur la période 1990–2013 (Landsat, Sentinel-2 n'existant qu'à partir de 2015).

## Prochaines étapes (Tâche 4)

- Ajouter `src/training/` et `src/evaluation/`, puis les étapes `train` et `evaluate` dans `dvc.yaml`.
- Suivre les expériences avec MLflow (paramètres, métriques, artefacts, modèle enregistré).
- Remplacer le prototype de fusion précoce par une fusion intermédiaire (encodeur image + encodeur tabulaire, représentations concaténées) dès que le volume d'images le permet.
- Étudier les ablations : image seule, tableau seul, fusion tardive, fusion précoce.

## Versionnement des données (DVC)

Depuis la racine du projet, initialiser Git si ce n'est pas déjà fait, puis installer et initialiser DVC :

```powershell
git init
python -m pip install dvc
dvc init
```

Configurer ensuite un stockage DVC (remplacer le chemin par un dossier local ou une URL de stockage accessible) et ajouter les données brutes :

```powershell
dvc remote add -d storage <chemin_ou_url>
dvc add data/raw
```

Pour exécuter le pipeline déclaré dans `dvc.yaml` :

```powershell
dvc repro
```

Attention : les commandes de `dvc.yaml` utilisent `configs/params.yaml`, donc le profil réel. Avec les données actuelles, `dvc repro` échoue volontairement à l'étape `align` car les images datent de 2023 et les données tabulaires s'arrêtent en 2013. Pour exécuter avec succès l'échantillon synthétique, utilisez plutôt :

```powershell
python scripts/make_sample_data.py
python -m src.pipeline --config configs/params.sample.yaml --offline
```

Le pipeline comporte neuf étapes, mais `dvc.yaml` en orchestre actuellement huit : l'étape `intermodal` n'y est pas déclarée. DVC ne réexécute que les étapes déclarées dont les dépendances ont changé.

## Intégration continue

`.github/workflows/ci.yml` exécute à chaque push : installation, vérification syntaxique, tests, puis pipeline complet sur l'échantillon.

## Traçabilité

- Logs par étape (horodatés).
- `reports/pipeline_stats.json` : statistiques de chaque étape.
- `manifests/<run_id>.json` : configuration, empreintes des entrées, commit Git, statut, erreurs.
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
