"""Chemins et constantes communes à tout le projet.

Tout est surchargeable par variables d'environnement, ce qui permet de garder les
données sur Google Drive (Colab) et le code sur GitHub :

    export PDBENCH_DATA=/content/drive/MyDrive/EY_DATA_PROJECT/3_DataSets
"""

from __future__ import annotations

import os
from pathlib import Path

import kagglehub

ROOT = Path(os.environ.get("ROOT", Path.cwd()))
PATH = kagglehub.dataset_download("rosemeenshaikh/india-weather-dataset-2020-2025")

RESULTS_DIR = Path(os.environ.get("RESULTS", ROOT / "results"))

# Graine unique : même découpage et mêmes résultats pour toute l'équipe.
SEED = 42

# Protocole commun (voir docs/protocole.md)
TEST_SIZE = 0.2
VAL_SIZE = 0.2
MAX_MISSING = 0.5  # colonnes avec plus de 50 % de NaN (mesuré sur le train) supprimées
