"""
Prétraitement de la consommation électrique (data.gouv) : dates, features
temporelles, suppression des NaN, split temporel train / val / test.

Usage :
    vp = Vulcain_Process("conso.csv", target="Consommation brute totale (MW)")
    X_train, y_train = vp.get_xy("train")
    X_val,   y_val   = vp.get_xy("val")
    X_test,  y_test  = vp.get_xy("test")
"""


"""
Liste des choses à faire encore : 
- traiter les nan avec  interpolation
- enlever les doublons

"""
import numpy as np
import pandas as pd

from .weather import add_weather

from config import TRAIN_DATE,TEST_DATE,VAL_DATE,END_DATE

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
PATH = "conso.csv"
DATE_COL = "Date - Heure"
TARGET = "Consommation brute totale (MW)"


# Colonnes à retirer : doublons de la date, statuts, et composantes de la cible
# (les garder créerait une fuite d'information).
COL_TO_DROP = [
    "Date",
    "Heure",
    "Consommation brute gaz (MW PCS 0°C) - NaTran",
    "Statut - NaTran",
    "Consommation brute gaz (MW PCS 0°C) - Teréga",
    "Statut - Teréga",
    "Consommation brute gaz totale (MW PCS 0°C)",
    "Consommation brute électricité (MW) - RTE",
    "Statut - RTE",
    "flag_ignore",
]



class Vulcain_Process:
    def __init__(self, path=PATH, target=TARGET, drop_feature_nan=True):
        """
        drop_feature_nan=True  : supprime aussi les lignes ayant un NaN dans les
                                 features (nécessaire pour ElasticNet / NN).
        drop_feature_nan=False : ne supprime que les lignes sans cible
                                 (LightGBM gère les NaN des features).
        """
        self.target = target
        self.drop_feature_nan = drop_feature_nan

        self.df = self._load(path)
        self._parse_dates()
        self.df = add_weather(self.df, date_col=DATE_COL)  # <- nouveau
        self._add_time_features()
        self._clean_nan()
        self._split()
        self._report()

    # ----------------------------------------------------------------------
    # Étapes de traitement
    # ----------------------------------------------------------------------
    def _load(self, path):
        df = pd.read_csv(path, sep=";")
        df = df.drop(columns=COL_TO_DROP, errors="ignore")
        if self.target not in df.columns:
            raise KeyError(
                f"Cible '{self.target}' introuvable. Colonnes disponibles : "
                f"{df.columns.tolist()}"
            )
        return df

    def _parse_dates(self):
        """ISO avec fuseau (UTC) -> heure de Paris, sans fuseau, triée."""
        ts = pd.to_datetime(self.df[DATE_COL], utc=True, errors="coerce")
        self.df[DATE_COL] = ts.dt.tz_convert("Europe/Paris").dt.tz_localize(None)

        n_nat = self.df[DATE_COL].isna().sum()
        if n_nat:
            print(f"{n_nat} dates illisibles supprimées")
        self.df = (
            self.df.dropna(subset=[DATE_COL])
            .sort_values(DATE_COL)
            .reset_index(drop=True)
        )
        self.df = self.df[(self.df[DATE_COL] >= TRAIN_DATE)&(self.df[DATE_COL] < END_DATE)]

    def _add_time_features(self):
        """Variables calendaires brutes + encodage cyclique sin/cos."""
        d = self.df[DATE_COL]
        hour = d.dt.hour + d.dt.minute / 60

        self.df["heure"] = hour
        self.df["jour_semaine"] = d.dt.dayofweek
        self.df["mois"] = d.dt.month
        self.df["jour_annee"] = d.dt.dayofyear
        self.df["weekend"] = (d.dt.dayofweek >= 5).astype(int)
        self.df["year"] = d.dt.year

        for name, value, period in [
            ("hour", hour, 24),
            ("dow", d.dt.dayofweek, 7),
            ("month", d.dt.month, 12),
            ("doy", d.dt.dayofyear, 366),
        ]:
            angle = 2 * np.pi * value / period
            self.df[f"{name}_sin"] = np.sin(angle)
            self.df[f"{name}_cos"] = np.cos(angle)

    def _clean_nan(self):
        """1) lignes sans cible (toujours) 2) lignes avec NaN features (option)."""
        nan_counts = self.df.isna().sum()
        self.nan_report = nan_counts[nan_counts > 0].sort_values(ascending=False)
        if not self.nan_report.empty:
            print("NaN par colonne avant nettoyage :")
            print(self.nan_report.to_string(), "\n")

        n0 = len(self.df)
        self.df = self.df.dropna(subset=[self.target])
        n1 = len(self.df)
        if self.drop_feature_nan:
            self.df = self.df.dropna()
        n2 = len(self.df)
        self.df = self.df.reset_index(drop=True)
        print(f"Lignes : {n0} -> {n1} (cible manquante) -> {n2} (NaN features)")

    def _split(self):
        """Split temporel : train < VAL_DATE <= val < TEST_DATE <= test."""
        d = self.df[DATE_COL]  # recalculé APRÈS le nettoyage : index alignés
        self.df_train = self.df[d < VAL_DATE].copy()
        self.df_val = self.df[(d >= VAL_DATE) & (d < TEST_DATE)].copy()
        self.df_test = self.df[d >= TEST_DATE].copy()

    def _report(self):
        print(
            f"train: {len(self.df_train)} | val: {len(self.df_val)} "
            f"| test: {len(self.df_test)}"
        )
        for name in ("train", "val", "test"):
            if len(getattr(self, f"df_{name}")) == 0:
                print(
                    f"ATTENTION : le jeu '{name}' est vide "
                    f"(plage des données : {self.df[DATE_COL].min()} -> "
                    f"{self.df[DATE_COL].max()})"
                )

    # ----------------------------------------------------------------------
    # Accès aux données prêtes pour le modèle
    # ----------------------------------------------------------------------
    def get_xy(self, split="train"):
        """Renvoie (X, y) sans la colonne date ni la cible dans X."""
        df = getattr(self, f"df_{split}")
        X = df.drop(columns=[DATE_COL, self.target])
        y = df[self.target]
        return X, y
