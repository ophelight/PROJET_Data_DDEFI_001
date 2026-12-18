from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from tqdm import tqdm
from . import elasticnet_model, lgbm_model, naive_model

optuna.logging.set_verbosity(optuna.logging.WARNING)

MODELS = dict(
    naive=naive_model,
    lgbm=lgbm_model,
    elasticnet=elasticnet_model,
)


class Model:
    """
    Modèle avec optimisation d'hyperparamètres en WALK-FORWARD.
    """

    def __init__(
        self,
        name,
        hparams=None,
        seed=0,
        dates=None,
        step_days=7,
        gap_days=1,
        window_days=None,
        tune_step_days=None,
    ):
        self.name = name
        self.module = MODELS[name]
        self.hp = {**self.module.DEFAULT_HPARAMS, **(hparams or {})}
        self.seed = seed
        self.dates = dates
        self.step = pd.Timedelta(days=step_days)
        self.step_days = step_days
        # Pas plus large pendant Optuna pour accélérer le tuning (par défaut = step_days)
        self.tune_step_days = tune_step_days or step_days
        self.gap = pd.Timedelta(days=gap_days)
        self.window = pd.Timedelta(days=window_days) if window_days else None

    # ------------------------------------------------------------------
    # Entraînement
    # ------------------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, n_trials=0):
        if n_trials > 0:
            if X_val is None or y_val is None:
                raise ValueError("X_val et y_val sont nécessaires pour le tuning")
            self.hp.update(self._tune(X, y, X_val, y_val, n_trials))

        if X_val is not None and y_val is not None:
            self.X_hist, self.y_hist = pd.concat([X, X_val]), pd.concat([y, y_val])
        else:
            self.X_hist, self.y_hist = X, y

        self.model = self.module.build(self.hp)
        self.model.fit(self.X_hist, self.y_hist)
        return self

    # ------------------------------------------------------------------
    # Walk-forward (pré-calcul vectorisé + NumPy slicing)
    # ------------------------------------------------------------------
    def _dates_of(self, X):
        if self.dates is None:
            raise ValueError("Passe dates=... (ex: v.df['Date - Heure']) à Model(...)")
        return self.dates.loc[X.index]

    def _precompute_splits(self, X_hist, y_hist, X_new, y_new, step_days):
        """Pré-calcule les slices d'indices une seule fois."""
        X_pool = pd.concat([X_hist, X_new])
        y_pool = pd.concat([y_hist, y_new])

        d_pool_s = self._dates_of(X_pool)
        d_new_s = self._dates_of(X_new)

        # Sécurité : s'assurer que les données sont strictement triées par date pour searchsorted
        if not d_pool_s.is_monotonic_increasing:
            order_pool = np.argsort(d_pool_s.to_numpy())
            X_pool = X_pool.iloc[order_pool]
            y_pool = y_pool.iloc[order_pool]
            d_pool_s = d_pool_s.iloc[order_pool]

        if not d_new_s.is_monotonic_increasing:
            order_new = np.argsort(d_new_s.to_numpy())
            X_new = X_new.iloc[order_new]
            y_new = y_new.iloc[order_new]
            d_new_s = d_new_s.iloc[order_new]

        X_pool_np = np.ascontiguousarray(X_pool.to_numpy(dtype=np.float32))
        y_pool_np = np.ascontiguousarray(y_pool.to_numpy(dtype=np.float32))
        X_new_np = np.ascontiguousarray(X_new.to_numpy(dtype=np.float32))
        y_new_np = np.ascontiguousarray(y_new.to_numpy(dtype=np.float32))

        d_pool = d_pool_s.to_numpy()
        d_new = d_new_s.to_numpy()

        step_td = np.timedelta64(step_days, "D")
        gap_td = np.timedelta64(self.gap)

        starts = pd.date_range(
            pd.Timestamp(d_new.min()).normalize(),
            pd.Timestamp(d_new.max()),
            freq=f"{step_days}D",
        ).to_numpy()

        te_starts = np.searchsorted(d_new, starts, side="left")
        te_ends = np.searchsorted(d_new, starts + step_td, side="left")
        tr_ends = np.searchsorted(d_pool, starts - gap_td, side="left")

        if self.window is not None:
            win_td = np.timedelta64(self.window)
            tr_starts = np.searchsorted(d_pool, starts - gap_td - win_td, side="left")
        else:
            tr_starts = np.zeros_like(tr_ends)

        splits = [
            (slice(int(tr_s), int(tr_e)), slice(int(te_s), int(te_e)))
            for tr_s, tr_e, te_s, te_e in zip(tr_starts, tr_ends, te_starts, te_ends)
            if te_e > te_s and tr_e > tr_s
        ]

        return X_pool_np, y_pool_np, X_new_np, y_new_np, splits, X_new.index

    def _walk_fast(self, hp, data_pack, trial=None):
        """Exécute le walk-forward sur tableaux NumPy pré-découpés."""
        X_pool_np, y_pool_np, X_new_np, y_new_np, splits, _ = data_pack

        preds = np.full(len(y_new_np), np.nan, dtype=np.float32)
        sse, n = 0.0, 0

        for i, (tr_sl, te_sl) in tqdm(enumerate(splits)):
            m = self.module.build(hp)
            m.fit(X_pool_np[tr_sl], y_pool_np[tr_sl])

            p = m.predict(X_new_np[te_sl])
            preds[te_sl] = p

            if trial is not None:
                diff = y_new_np[te_sl] - p
                sse += float(np.dot(diff, diff))
                n += te_sl.stop - te_sl.start
                trial.report(np.sqrt(sse / n), step=i)
                if trial.should_prune():
                    raise optuna.TrialPruned()

        return preds

    def _tune(self, X, y, X_val, y_val, n_trials):
        # Utilise tune_step_days (ex: 14 ou 28) pour aller beaucoup plus vite pendant Optuna
        data_pack = self._precompute_splits(
            X, y, X_val, y_val, step_days=self.tune_step_days
        )
        y_val_np = data_pack[3]

        def objective(trial):
            hp = dict(self.hp)
            for k, (lo, hi, log) in self.module.SEARCH_SPACE.items():
                if isinstance(lo, int):
                    hp[k] = trial.suggest_int(k, lo, hi, log=log)
                else:
                    hp[k] = trial.suggest_float(k, lo, hi, log=log)

            p = self._walk_fast(hp, data_pack, trial=trial)
            valid = ~np.isnan(p)
            diff = y_val_np[valid] - p[valid]
            return float(np.sqrt(np.dot(diff, diff) / len(diff)))

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(n_startup_trials=5, seed=self.seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
        self.study_ = study
        print(f"Best HP : {study.best_params}")
        return study.best_params

    # ------------------------------------------------------------------
    # Prédiction
    # ------------------------------------------------------------------
    def predict(self, X: pd.DataFrame, y: pd.Series = None) -> pd.Series:
        """Prédiction avec le modèle figé. Pour le modèle naïf, passe y=y_test
        afin qu'il puisse recopier J-7 tout au long du test."""
        if self.name == "naive":
            # On injecte les dates directement en DataFrame pour que SeasonalNaiveRegressor les lise
            X_with_date = pd.DataFrame(index=self._dates_of(X))
            preds = self.model.predict(X_with_date, y=y)
            return pd.Series(preds, index=X.index, name="y_hat")

        return pd.Series(self.model.predict(X), index=X.index, name="y_hat")

    def predict_walk_forward(self, X_new, y_new) -> pd.Series:
        """Prédiction walk-forward bloc par bloc."""
        if self.name == "naive":
            return self.predict(X_new, y=y_new)

        data_pack = self._precompute_splits(
            self.X_hist, self.y_hist, X_new, y_new, step_days=self.step_days
        )
        preds = self._walk_fast(self.hp, data_pack, trial=None)
        idx = data_pack[5]
        return pd.Series(preds, index=idx, name="y_hat").reindex(X_new.index)

    # ------------------------------------------------------------------
    # Analyse & Visualisation
    # ------------------------------------------------------------------
    def weights(self, X, top=20, path: str = "results/analysis", plot=True):
        """Importance des variables (SHAP pour lgbm, coefficients pour elasticnet)."""
        w = self.module.weights_factors(self.model, X)
        if plot:
            out = Path(path)
            out.mkdir(parents=True, exist_ok=True)

            d = w.head(top)["importance"][::-1]
            fig, ax = plt.subplots(figsize=(9, 0.35 * len(d) + 1.8))
            d.plot.barh(ax=ax, color="#2b5c8f")
            ax.set_title(
                f"{self.name} : importance des variables (top {len(d)})",
                fontsize=12,
                pad=10,
            )
            ax.set_xlabel("Contribution moyenne |.| à la prédiction", fontsize=10)
            ax.grid(axis="x", linestyle="--", alpha=0.5)

            fig.savefig(
                out / "Importance_des_features.png",
                dpi=300,
                bbox_inches="tight",
                facecolor="white",
            )
            plt.close(fig)
        return w

    def optuna_hist(self, path: str = "results/analysis", plot: bool = True):
        """Sauvegarde l'historique d'optimisation Optuna en haute résolution."""
        study = self.study_
        if plot:
            out = Path(path)
            out.mkdir(parents=True, exist_ok=True)

            ax = optuna.visualization.matplotlib.plot_optimization_history(study)
            fig = ax.get_figure()
            fig.set_size_inches(10, 5)
            ax.set_title("Historique d'optimisation Optuna", fontsize=12, pad=10)
            ax.grid(True, linestyle="--", alpha=0.5)

            fig.savefig(
                out / "Historique_optimisation.png",
                dpi=300,
                bbox_inches="tight",
                facecolor="white",
            )
            plt.close(fig)
        return study
