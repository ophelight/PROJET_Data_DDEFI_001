import optuna
import pandas as pd
from sklearn.metrics import root_mean_squared_error as rmse
import matplotlib.pyplot as plt
from pathlib import Path
from . import elasticnet_model, lgbm_model

optuna.logging.set_verbosity(optuna.logging.WARNING)

# nom -> module (chaque module contient DEFAULT_HPARAMS, SEARCH_SPACE, build)
MODELS = dict(
    lgbm=lgbm_model,
    elasticnet=elasticnet_model,
)

#TEST

class Model:
    def __init__(self, name, hparams=None, seed=0):
        self.name = name
        self.module = MODELS[name]
        self.hp = {**self.module.DEFAULT_HPARAMS, **(hparams or {})}
        self.seed = seed

    def fit(self, X, y, X_val=None, y_val=None, n_trials=0):
        """n_trials > 0 : cherche d'abord les meilleurs hyperparamètres (Optuna)."""
        if n_trials > 0:
            if X_val is None or y_val is None:
                raise ValueError("X_val et y_val sont nécessaires pour le tuning")
            self.hp.update(self._tune(X, y, X_val, y_val, n_trials))
        self.model = self.module.build(self.hp)
        self.model.fit(X, y)
        return self

    def _tune(self, X, y, X_val, y_val, n_trials):
        def objective(trial):
            hp = dict(self.hp)
            for k, (lo, hi, log) in self.module.SEARCH_SPACE.items():
                if isinstance(lo, int):
                    hp[k] = trial.suggest_int(k, lo, hi, log=log)
                else:
                    hp[k] = trial.suggest_float(k, lo, hi, log=log)
            m = self.module.build(hp)
            m.fit(X, y)
            return rmse(y_val, m.predict(X_val))

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.seed),
        )
        study.optimize(objective, n_trials=n_trials)
        self.study_ = study
        return study.best_params

    def predict(self, X: pd.DataFrame) -> pd.Series:
        return pd.Series(self.model.predict(X), index=X.index, name="y_hat")

    def weights(self, X, top=20,path : str="results/analysis", plot=True):
        """Importance des variables (SHAP pour lgbm, coefficients pour elasticnet).
        X : données sur lesquelles on explique le modèle (ex: le test)."""
        w = self.module.weights_factors(self.model, X)
        if plot:
            d = w.head(top)["importance"][::-1]
            fig, ax = plt.subplots(figsize=(7, 0.3 * len(d) + 1.5))
            d.plot.barh(ax=ax)
            ax.set_title(f"{self.name} : importance des variables (top {len(d)})")
            ax.set_xlabel("contribution moyenne |.| à la prédiction")
            fig.tight_layout()
            out = Path(path)
            out.mkdir(parents=True, exist_ok=True)
            fig.savefig(out / "Importance des features.png", dpi=130)
        return w
