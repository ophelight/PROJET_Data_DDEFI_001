"""
L'objectif de ce fichier est de rendre compte de l'état des données :
- nettoyage des données pour les rendre exploitables
- export d'une analyse complète du dataset
"""


"""
Liste des variables que j'aimerais pouvoir avoir stp :)
- log de prcp
- cos et sin du mois
- valeur de la pluie l'année passée
- moyenne saisonnière sur 2020:2024 de prcp par mois puis par année
- delta : tmin-tmax
- régime de pression ? 
- moyenne saisonnière sur 2020:2024 différenciée dans le temps
- cumul de la pluie pour chaque année
- la moyenne de chaque valeurs (sauf prcp) des stations a cote de celle demandée

"""
import os

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from DDEFI_VOL.config import PATH, TEST_DATE, VAL_DATE


class Vulcain_Process:
    def __init__(self, path=PATH, ciudad: str = "Mumbai"):
        if os.path.isdir(path):
            fichiers_csv = [f for f in os.listdir(path) if f.endswith(".csv")]
            if not fichiers_csv:
                raise FileNotFoundError(f"Aucun fichier CSV trouvé dans {path}")
            path = os.path.join(path, fichiers_csv[0])

        self.df = pd.read_csv(path)

        # JE le mets la en attendant qu'il migre dans la fonction adaptée
        self.df=self.df[self.df.city==ciudad]
        self.df.drop("city", axis=1, inplace=True)
        self.df["date"] = pd.to_datetime(
            self.df["date"],
            format="%Y-%m-%d %H:%M:%S",
            errors="coerce",
        ).dt.normalize()
        self.df.drop(["wspd"],axis=1,inplace=True)

        month = pd.to_datetime(self.df["date"]).dt.month
        angle = 2 * np.pi * month / 12

        # self.df["month_cos"] = np.cos(angle)
        # self.df["month_sin"] = np.sin(angle)
        #
        # # # pluie moyenne du même mois sur les années précédentes (jamais l'année en cours)
        # # self.df["mean_prcp"] = self.df.groupby(self.df.date.dt.month).prcp.transform(
        # #     lambda s: s.shift(1).expanding().mean()
        # # )
        # self.df["pres_lag1"] = self.df.pres.shift(1)
        # self.df["temp_lag1"] = self.df.tavg.shift(1)
        self.df["delta_temp"] = (self.df.tmax - self.df.tmin)
        # self.df["delta_temp_lag1"] = (self.df.tmax - self.df.tmin).shift(1)


        self.df_train = self.df[self.df.date < VAL_DATE]
        self.df_val = self.df[(self.df.date >= VAL_DATE )& (self.df.date < TEST_DATE)]
        self.df_test = self.df[self.df.date >= TEST_DATE]

        self.ciudad = ciudad

    # Data Processing
    def TRAITEMENT_GENERALE(self):
        """
        Assure le nettoyage du dataset
        :return:
        dataset nettoyé
        """
        self._process_NaN()
        self._process_outliers()
        self._process_encoding()
        self._process_spaciotemp()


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
        if "city" in self.df.columns:
            self.df.drop("city", axis=1, inplace=True)
        # self.df["date"] =  pd.to_datetime(self.df["date"], format="%Y-%m-%d", errors="coerce")

    def _process_encoding(self):
        """
        process les variables catégorielle HotOneEncoding ou MAPPING
        :return:
        """
        return

    def add_features(self, df):
        """Ajoute les variables dérivées de l'ingénierie de données."""
        df_features = df.copy()

        # Ajout du mois pour les analyses de saisonnalité
        if 'date' in df_features.columns:
            df_features['month'] = df_features['date'].dt.month

        # Ajout de l'amplitude thermique quotidienne
        if 'tmax' in df_features.columns and 'tmin' in df_features.columns:
            df_features['thermal_range'] = df_features['tmax'] - df_features['tmin']