"""
L'objectif de ce fichier est de rendre compte des résultats :
- calcul des métriques d'erreur
- export des résultats
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import stats
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


class Athena:
    """Analyse des résultats d'UN modèle.

    y_true, y_pred : valeurs réelles / prédites sur la période de test
    y_hist         : historique d'entraînement (sert au MASE et au contexte du graphe).
                     Si son index est un DatetimeIndex, il est tracé avant le test.
    dates          : dates du test (même longueur que y_true) ; accepte aussi historique + test collés
    dates_hist     : (optionnel) dates de y_hist, si y_hist n'a pas déjà un DatetimeIndex
    season         : saisonnalité du modèle naïf pour le MASE (1 = naïf simple, 7 = hebdo, 12 = mensuel...)
    folds          : (optionnel) numéro de fold de chaque ligne, pour comparer les folds
    """

    def __init__(
        self,
        y_true,
        y_pred,
        y_hist,
        dates,
        name="model",
        season=1,
        folds=None,
        dates_hist=None,
    ):
        self.name = name
        self.season = season

        y_hist = pd.Series(y_hist)
        dates = pd.to_datetime(np.asarray(dates))
        n_hist, n_test = len(y_hist), len(y_true)

        if (
            len(dates) == n_hist + n_test
        ):  # dates = historique + test collés : on sépare
            dates_hist, dates = dates[:n_hist], dates[n_hist:]
        elif len(dates) != n_test:
            raise ValueError(
                f"dates a {len(dates)} éléments : attendu {n_test} (test seul) "
                f"ou {n_hist + n_test} (historique + test)"
            )
        if dates_hist is not None:
            y_hist.index = pd.to_datetime(np.asarray(dates_hist))
        self.y_hist = y_hist

        self.df = pd.DataFrame(
            {
                "date": dates,
                "y_true": np.asarray(y_true, dtype=float),
                "y_pred": np.asarray(y_pred, dtype=float),
            }
        )
        if folds is not None:
            self.df["fold"] = np.asarray(folds)
        self.df = self.df.sort_values("date").reset_index(drop=True)
        self.df["residu"] = self.df.y_true - self.df.y_pred
        self.df["abs_err"] = self.df.residu.abs()

        self.metrics_dict = self.metrics()

    # ------------------------------------------------------------------ #
    # MÉTRIQUES
    # ------------------------------------------------------------------ #
    def metrics(self, df=None):
        d = self.df if df is None else df
        yt, yp = d.y_true, d.y_pred
        mae = mean_absolute_error(yt, yp)

        # MASE : erreur / erreur d'un modèle naïf calculée sur l'historique (<1 = on bat le naïf)
        h = self.y_hist.dropna().to_numpy(dtype=float)
        naive = (
            np.abs(h[self.season :] - h[: -self.season]).mean()
            if len(h) > self.season
            else np.nan
        )

        nz = yt != 0  # MAPE impossible quand y_true = 0
        return {
            "rmse": root_mean_squared_error(yt, yp),
            "mae": mae,
            "bias": d.residu.mean(),  # >0 : le modèle sous-estime en moyenne
            "mape_%": 100 * (d.abs_err[nz] / yt[nz].abs()).mean()
            if nz.any()
            else np.nan,
            "smape_%": 100
            * (2 * d.abs_err / (yt.abs() + yp.abs()).replace(0, np.nan)).mean(),
            "r2": r2_score(yt, yp),
            "mase": mae / naive if naive and naive > 0 else np.nan,
        }

    def metrics_by_fold(self):
        if "fold" not in self.df:
            raise ValueError("Passer folds=... au constructeur")
        return pd.DataFrame({f: self.metrics(g) for f, g in self.df.groupby("fold")}).T

    # ------------------------------------------------------------------ #
    # GRAPHIQUES : chacun dessine sur un axe `ax`
    # ------------------------------------------------------------------ #
    def plot_forecast(self, ax, n_hist=100):
        """Historique + réel + prédiction dans le temps."""
        if isinstance(self.y_hist.index, pd.DatetimeIndex):
            ax.plot(
                self.y_hist.index[-n_hist:],
                self.y_hist.values[-n_hist:],
                color="gray",
                label="historique",
            )
        ax.plot(self.df.date, self.df.y_true, color="black", label="réel")
        ax.plot(self.df.date, self.df.y_pred, color="tab:red", label="prédit")
        ax.set_title("Prévision vs réel")
        ax.legend()

    def plot_forecast_zoom(self, ax, n=60):
        """Zoom sur les n premiers points du test."""
        d = self.df.head(n)
        ax.plot(d.date, d.y_true, "o-", color="black", ms=3, label="réel")
        ax.plot(d.date, d.y_pred, "o-", color="tab:red", ms=3, label="prédit")
        ax.fill_between(d.date, d.y_true, d.y_pred, color="tab:red", alpha=0.15)
        ax.set_title(f"Zoom : {len(d)} premiers points du test")
        ax.legend()

    def plot_scatter(self, ax):
        """Réel vs prédit : les points doivent suivre la diagonale."""
        ax.scatter(self.df.y_true, self.df.y_pred, s=8, alpha=0.5)
        lo, hi = (
            self.df[["y_true", "y_pred"]].min().min(),
            self.df[["y_true", "y_pred"]].max().max(),
        )
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlabel("réel")
        ax.set_ylabel("prédit")
        ax.set_title("Réel vs prédit")

    def plot_residuals_time(self, ax):
        """Résidus dans le temps : on ne veut ni tendance, ni dérive, ni saisonnalité."""
        ax.plot(self.df.date, self.df.residu, lw=0.8)
        ax.axhline(0, color="k", lw=1)
        ax.set_title("Résidus dans le temps")

    def plot_residuals_hist(self, ax):
        """Distribution des résidus (courbe normale en rouge pour comparer)."""
        r = self.df.residu
        ax.hist(r, bins=40, density=True, alpha=0.7)
        x = np.linspace(r.min(), r.max(), 200)
        ax.plot(x, stats.norm.pdf(x, r.mean(), r.std()), "r")
        ax.axvline(0, color="k", lw=1)
        ax.set_title(f"Distribution des résidus (biais = {r.mean():.3g})")

    def plot_qq(self, ax):
        """QQ-plot : points sur la droite = résidus ~ normaux (queues lourdes = gros écarts)."""
        stats.probplot(self.df.residu, dist="norm", plot=ax)
        ax.set_title("QQ-plot des résidus")

    def plot_acf(self, ax, nlags=40):
        """Autocorrélation des résidus : barres hors de la bande = signal que le modèle a raté."""
        r = self.df.residu.to_numpy() - self.df.residu.mean()
        n = len(r)
        nlags = min(nlags, n - 2)
        acf = [np.sum(r[: n - k] * r[k:]) / np.sum(r * r) for k in range(nlags + 1)]
        ax.bar(range(1, nlags + 1), acf[1:], width=0.3)  # lag 0 (=1) omis
        b = 1.96 / np.sqrt(n)
        ax.axhline(b, color="r", ls="--", lw=1)
        ax.axhline(-b, color="r", ls="--", lw=1)
        ax.set_xlabel("lag")
        ax.set_title("Autocorrélation des résidus")

    def plot_residuals_vs_pred(self, ax):
        """Résidus vs prédit : un entonnoir = l'erreur grandit avec le niveau (hétéroscédasticité)."""
        ax.scatter(self.df.y_pred, self.df.residu, s=8, alpha=0.5)
        ax.axhline(0, color="k", lw=1)
        ax.set_xlabel("prédit")
        ax.set_title("Résidus vs prédit")

    def plot_error_by_month(self, ax):
        g = self.df.groupby(self.df.date.dt.month)
        ax.boxplot([x.residu.values for _, x in g])
        ax.set_xticks(range(1, len(g) + 1))
        ax.set_xticklabels([m for m, _ in g])
        ax.axhline(0, color="k", lw=1)
        ax.set_title("Résidus par mois")

    def plot_error_by_weekday(self, ax):
        g = self.df.groupby(self.df.date.dt.dayofweek)
        jours = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]
        ax.boxplot([x.residu.values for _, x in g])
        ax.set_xticks(range(1, len(g) + 1))
        ax.set_xticklabels([jours[d] for d, _ in g])
        ax.axhline(0, color="k", lw=1)
        ax.set_title("Résidus par jour de semaine")

    def plot_rolling_mae(self, ax, window=30):
        """MAE glissante : le modèle se dégrade-t-il avec le temps ?"""
        w = min(window, len(self.df))
        ax.plot(self.df.date, self.df.abs_err.rolling(w, min_periods=1).mean())
        ax.set_title(f"MAE glissante ({w} points)")

    def plot_error_by_fold(self, ax):
        """RMSE et MAE par fold (nécessite folds=...)."""
        m = self.metrics_by_fold()[["rmse", "mae"]]
        m.plot.bar(ax=ax, rot=0)
        ax.set_title("Erreur par fold")

    # ------------------------------------------------------------------ #
    # ASSEMBLAGE ET SAUVEGARDE
    # ------------------------------------------------------------------ #
    def _plots(self):
        plots = {
            "forecast": self.plot_forecast,
            "forecast_zoom": self.plot_forecast_zoom,
            "scatter": self.plot_scatter,
            "residuals_time": self.plot_residuals_time,
            "residuals_hist": self.plot_residuals_hist,
            "qq": self.plot_qq,
            "acf": self.plot_acf,
            "residuals_vs_pred": self.plot_residuals_vs_pred,
            "error_by_month": self.plot_error_by_month,
            "error_by_weekday": self.plot_error_by_weekday,
            "rolling_mae": self.plot_rolling_mae,
        }
        if "fold" in self.df:
            plots["error_by_fold"] = self.plot_error_by_fold
        return plots

    def plot_results(self):
        """Tableau de bord : tous les graphiques sur une seule figure."""
        plots = self._plots()
        ncols = 2
        nrows = int(np.ceil(len(plots) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.6 * nrows))
        axes = np.atleast_1d(axes).ravel()
        for ax, fn in zip(axes, plots.values()):
            fn(ax)
        for ax in axes[len(plots) :]:
            ax.axis("off")
        txt = " | ".join(f"{k}={v:.3g}" for k, v in self.metrics_dict.items())
        fig.suptitle(f"{self.name}  —  {txt}", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.98])
        return fig

    def save(self, folder="results/analysis"):
        """Sauvegarde : tableau de bord, un PNG par graphique, métriques et prédictions en CSV."""
        out = Path(folder) / self.name
        out.mkdir(parents=True, exist_ok=True)

        fig = self.plot_results()
        fig.savefig(out / "dashboard.png", dpi=130)
        plt.close(fig)

        for key, fn in self._plots().items():
            fig, ax = plt.subplots(figsize=(8, 4))
            fn(ax)
            fig.tight_layout()
            fig.savefig(out / f"{key}.png", dpi=130)
            plt.close(fig)

        pd.Series(self.metrics_dict, name=self.name).to_csv(out / "metrics.csv")
        self.df.to_csv(out / "predictions.csv", index=False)
        if "fold" in self.df:
            self.metrics_by_fold().to_csv(out / "metrics_by_fold.csv")
        return out


# ---------------------------------------------------------------------- #
# COMPARAISON DE PLUSIEURS MODÈLES
# ---------------------------------------------------------------------- #
def compare(athenas: dict, folder=None):
    """athenas = {"lgbm": Athena(...), "elasticnet": Athena(...), ...}

    Retourne (tableau de métriques, figure). Si folder est donné, sauvegarde les deux.
    """
    table = pd.DataFrame({n: a.metrics_dict for n, a in athenas.items()}).T

    fig, axes = plt.subplots(3, 2, figsize=(14, 11))
    ax = axes.ravel()

    # 1. prévisions superposées
    first = next(iter(athenas.values()))
    ax[0].plot(first.df.date, first.df.y_true, color="black", lw=1.5, label="réel")
    for n, a in athenas.items():
        ax[0].plot(a.df.date, a.df.y_pred, lw=1, label=n)
    ax[0].set_title("Prévisions des modèles")
    ax[0].legend()

    # 2-3. barres RMSE et MASE
    table["rmse"].plot.bar(ax=ax[1], rot=0)
    ax[1].set_title("RMSE (plus bas = mieux)")
    table["mase"].plot.bar(ax=ax[2], rot=0)
    ax[2].axhline(1, color="r", ls="--", lw=1)
    ax[2].set_title("MASE (< 1 : bat le modèle naïf)")

    # 4. distribution des erreurs absolues
    ax[3].boxplot([a.df.abs_err for a in athenas.values()])
    ax[3].set_xticks(range(1, len(athenas) + 1))
    ax[3].set_xticklabels(list(athenas))
    ax[3].set_title("Erreurs absolues")

    # 5. erreur cumulée : la pente la plus faible gagne
    for n, a in athenas.items():
        ax[4].plot(a.df.date, a.df.abs_err.cumsum(), label=n)
    ax[4].set_title("Erreur absolue cumulée")
    ax[4].legend()

    # 6. MAE glissante
    for n, a in athenas.items():
        ax[5].plot(
            a.df.date,
            a.df.abs_err.rolling(min(30, len(a.df)), min_periods=1).mean(),
            label=n,
        )
    ax[5].set_title("MAE glissante")
    ax[5].legend()

    fig.tight_layout()

    if folder:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        table.to_csv(out / "comparison_metrics.csv")
        fig.savefig(out / "comparison.png", dpi=130)
    return table, fig
