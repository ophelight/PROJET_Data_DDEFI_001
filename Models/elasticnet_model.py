import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Hyperparamètres par défaut
DEFAULT_HPARAMS = dict(alpha=0.013130280280658591, l1_ratio=1, max_iter=10_000)

# Espace de recherche Optuna : nom -> (min, max, échelle_log)
SEARCH_SPACE = dict(
    alpha=(1e-4, 10.0, True),
    # l1_ratio=(0.05,1, False),
)


def build(hp):
    """Retourne un modèle sklearn prêt à être entraîné."""
    return make_pipeline(
        SimpleImputer(strategy="median"),  # remplace les NaN (lags du début de série)
        StandardScaler(),  # indispensable pour ElasticNet
        ElasticNet(**hp),
    )


def weights_factors(model, X):
    """Poids de chaque variable.

    - coef       : coefficient du modèle (variables standardisées => comparables entre elles).
                   Un coef à 0 = variable éliminée par la pénalité L1.
    - importance : moyenne de |coef * valeur standardisée| = contribution moyenne à la
                   prédiction, dans l'unité de la cible (même sens que l'importance SHAP du LGBM).
    """
    prep, reg = model[:-1], model[-1]  # (imputer + scaler), ElasticNet
    Xt = pd.DataFrame(prep.transform(X), columns=prep.get_feature_names_out())
    contrib = Xt * reg.coef_
    return pd.DataFrame(
        {
            "importance": contrib.abs().mean(),
            "coef": pd.Series(reg.coef_, index=Xt.columns),
        }
    ).sort_values("importance", ascending=False)
