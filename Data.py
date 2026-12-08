"""
L'objectif de ce fichier est de rendre compte de l'état des données :
- nettoyage des données pour les rendre exploitables
- export d'une analyse complète du dataset
"""

import os

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PATH = kagglehub.dataset_download("rosemeenshaikh/india-weather-dataset-2020-2025")
print("Path to dataset files:", PATH)


class Vulcain:
    def __init__(self, path=PATH):
        if os.path.isdir(path):
            fichiers_csv = [f for f in os.listdir(path) if f.endswith(".csv")]
            if not fichiers_csv:
                raise FileNotFoundError(f"Aucun fichier CSV trouvé dans {path}")
            path = os.path.join(path, fichiers_csv[0])

        self.df = pd.read_csv(path)

    # Data Processing
    def cleaning_dataset(self):
        """
        Assure le nettoyage du dataset
        :return:
        dataset nettoyé
        """
        self._process_NaN()
        self._process_outliers()
        self._process_encoding()
        self._process_spaciotemp()
        return

    def _process_NaN(self):
        """
        GERE LES NAN
        """
        return

    def _process_outliers(self):
        """
        GERE LES OUTLIERS
        """
        return

    def _process_spaciotemp(self):
        """
        DEFINIT :
        - quelles colonnes drop ?
        - de quand à quand on travaille ?
        - quelle selection catégorielle ?
        """
        return

    def _process_encoding(self):
        """
        process les variables catégorielle HotOneEncoding ou MAPPING
        :return:
        """
        return

    # EDA
    def compute_EDA(self):
        self._plot_corr()
        self._plot_distribution()
        self._plot_info()
        return

    def _plot_corr(self):
        """
        AFFICHE LA MATRICE DES CORRELATIONS
        """
        return

    def _plot_distribution(self):
        """
        AFFICHE LA DISTRIBUTION UNIVARIEE / BIVARIEE
        """
        return

    def _plot_info(self):
        """
        AFFICHE LES CARACTERISTIQUES DU DATASET :
        - quelles colonnes ?
        - cb de NaN ?
        """
        return
