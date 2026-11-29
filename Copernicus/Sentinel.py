"""Point d'entrée historique de la collecte Sentinel-2.

La logique de collecte a été refactorisée dans src/ingestion/image.py (Tâche 3) :
paramètres externalisés, reprise de téléchargement, logs et contrôles qualité.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.ingestion.image import ingest_images  # noqa: E402

if __name__ == "__main__":
    print(ingest_images(load_config()))
