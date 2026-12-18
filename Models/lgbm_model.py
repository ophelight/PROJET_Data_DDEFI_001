import pandas as pd
from lightgbm import LGBMRegressor

DEFAULT_HPARAMS = dict(
    n_estimators=300,
    metric="rmse",
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=0,
    verbose=-1,
    objective="regression",
)

# Entiers (ex: 8, 128) -> suggest_int ; flottants (ex: 0.01) -> suggest_float
SEARCH_SPACE = dict(
    learning_rate=(0.01, 0.3, True),
    num_leaves=(8, 128, True),
    min_child_samples=(5, 100, True),
    subsample=(0.5, 1.0, False),
    colsample_bytree=(0.5, 1.0, False),
    reg_alpha=(1e-3, 10.0, True),
    reg_lambda=(1e-3, 10.0, True),
)


def build(hp):
    return LGBMRegressor(**hp)


def weights_factors(model, X):
    """Importance SHAP de chaque variable.

    Pour chaque ligne de X, LightGBM calcule la contribution (SHAP) de chaque variable à la
    prédiction. L'importance = moyenne de |contribution|, exprimée dans l'unité de la cible.
    """
    contrib = model.predict(X, pred_contrib=True)[
        :, :-1
    ]  # dernière colonne = valeur de base
    shap = pd.DataFrame(contrib, columns=X.columns, index=X.index)
    return pd.DataFrame({"importance": shap.abs().mean()}).sort_values(
        "importance", ascending=False
    )
