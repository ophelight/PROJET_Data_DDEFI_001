import pandas as pd
from Data.EDA import Vulcain_EDA
from Data.Process import Vulcain_Process
from Models.base import Model
from Results import Athena

MODEL_NAME = "lgbm"
TARGET = "Consommation brute totale (MW)"
N_TRIALS = 10
NAME_RESULTS = f"{MODEL_NAME}-{TARGET}"


v = Vulcain_Process()


df_train = v.df_train.copy()
df_val = v.df_val.copy()
df_test = v.df_test.copy()


exclude = {"Date - Heure", "Date", "Heure", TARGET}
feature_cols = [c for c in df_train.columns if c not in exclude]

X_train, y_train = df_train[feature_cols].copy(), df_train[TARGET].copy() / 1000
X_val, y_val = df_val[feature_cols].copy(), df_val[TARGET].copy() / 1000
X_test, y_test = df_test[feature_cols].copy(), df_test[TARGET].copy() / 1000

print(f"Situation : Création du modèle")
m = Model(
    MODEL_NAME, dates=v.df["Date - Heure"], step_days=7, gap_days=1
)  # dates en plus
print(f"Situation : Entrainement du modèle")
m.fit(
    X_train, y_train, X_val, y_val, n_trials=N_TRIALS
)  # inchangé : le tuning est maintenant en walk-forward
print(f"Situation : Opti terminée")
print(f"Situation : Extraction des poids")
w = m.weights(
    df_test[feature_cols], path=f"results/analysis/{NAME_RESULTS}", plot=True
)

print(f"Situation : prédiction des données")
y_hat = m.predict_walk_forward(X_test, y_test)  # remplace m.predict(X_test)
print(f"Situation : données prédites")

a = Athena(
    y_true=y_test,
    y_pred=y_hat,
    y_hist=pd.concat(
        [y_train, y_val], axis=0, ignore_index=True
    ),  # Series avec un DatetimeIndex
    dates=v.df["Date - Heure"],
    name=NAME_RESULTS,
    season=4,  # 7 si données journalières avec cycle hebdo           # optionnel, vient de rolling_backtest
)
print(f"Situation : sorties des métrics")
a.metrics_dict  # dictionnaire de métriques
print(f"Situation : affichages des résultats")
a.plot_results()  # tableau de bord à l'écran
a.save("results/analysis")  # PNG, metrics.csv, predictions.csv
