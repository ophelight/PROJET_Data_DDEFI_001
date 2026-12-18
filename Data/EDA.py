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
from Data.Process import Vulcain_Process
from PROJET_Data_DDEFI_001.config import PATH

# TEST


class Vulcain_EDA:
    def __init__(self):
        self.df = Vulcain_Process().df

    def compute_EDA(self):
        """
        Réalise l'EDA complète
        """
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
