import numpy as np
import pandas as pd

DEFAULT_HPARAMS = {
    "lag_days": 7,
    "date_col": "Date - Heure",
}

SEARCH_SPACE = {}


class SeasonalNaiveRegressor:
    """
    Baseline naïve hebdomadaire : prédit y(j, h) = y(j - 7, h).
    """

    def __init__(self, lag_days=7, date_col="Date - Heure"):
        self.lag = pd.Timedelta(days=lag_days)
        self.date_col = date_col

    def _extract_dates(self, X):
        if isinstance(X, pd.DataFrame):
            if isinstance(X.index, pd.DatetimeIndex):
                return pd.Series(X.index, index=X.index)
            if self.date_col in X.columns:
                return pd.to_datetime(X[self.date_col])
            raise ValueError(f"Dates introuvables dans '{self.date_col}' ou l'index.")
        # Cas tableau NumPy int64 (nanosecondes) envoyé par _walk_fast
        return pd.Series(pd.to_datetime(X[:, 0]))

    def fit(self, X, y):
        dates = self._extract_dates(X)
        s = pd.Series(np.asarray(y, dtype=np.float32), index=dates.to_numpy())
        # Si doublons de dates, on garde la dernière valeur connue
        self.history_ = s[~s.index.duplicated(keep="last")].sort_index()
        return self

    def predict(self, X, y=None):
        """
        Si `y` est fourni (ex: y_test), ajoute les observations passées au pool
        pour pouvoir recopier J-7 sur toute la période de test (sans fuite du futur,
        car chaque point t lit uniquement t - 7 jours).
        """
        dates = self._extract_dates(X)
        target_dates = dates - self.lag

        if y is not None:
            s_new = pd.Series(np.asarray(y, dtype=np.float32), index=dates.to_numpy())
            pool = pd.concat([self.history_, s_new])
            pool = pool[~pool.index.duplicated(keep="last")].sort_index()
        else:
            pool = self.history_

        # Recherche exacte ou dernière valeur connue avant (t - 7j)
        preds = pool.reindex(target_dates.to_numpy(), method="ffill")
        return preds.to_numpy(dtype=np.float32)


def build(hp):
    return SeasonalNaiveRegressor(
        lag_days=hp.get("lag_days", 7),
        date_col=hp.get("date_col", "Date - Heure"),
    )


def weights_factors(model, X):
    cols = (
        X.columns
        if isinstance(X, pd.DataFrame)
        else [f"f_{i}" for i in range(X.shape[1])]
    )
    return pd.DataFrame({"importance": 0.0}, index=cols)
