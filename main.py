from Data.EDA import Vulcain_EDA
from Data.Process import Vulcain_Process
from Results import Athena
from Models.base import Model
import pandas as pd


CITY_NAME = "Delhi"
MODEL_NAME = "elasticnet"
TARGET = "prcp"
N_TRIALS = 200
NAME_RESULTS = f"{MODEL_NAME}-{TARGET}-{CITY_NAME}"


v = Vulcain_Process(ciudad=CITY_NAME)


df_train = v.df_train.copy()
df_val = v.df_val.copy()
df_test = v.df_test.copy()



exclude = {TARGET, "date"}
feature_cols = [c for c in df_train.columns if c not in exclude]

X_train, y_train = df_train[feature_cols].copy(), df_train[TARGET].copy()
X_val, y_val = df_val[feature_cols].copy(), df_val[TARGET].copy()
X_test, y_test = df_test[feature_cols].copy(), df_test[TARGET].copy()





m = Model(MODEL_NAME)  # ou "elasticnet"
m.fit(X_train, y_train, X_val, y_val, n_trials=N_TRIALS)  # tuning
print(f"Model HP : {m.hp}")
w = m.weights(df_test[feature_cols],path=f"results/analysis/{NAME_RESULTS}",plot=True)
y_hat = m.predict(X_test)


a = Athena(
    y_true=y_test, y_pred=y_hat,
    y_hist=pd.concat([y_train, y_val], axis=0, ignore_index=True),                # Series avec un DatetimeIndex
    dates=v.df["date"],
    name=NAME_RESULTS, season=4,         # 7 si données journalières avec cycle hebdo           # optionnel, vient de rolling_backtest
)
a.metrics_dict       # dictionnaire de métriques
a.plot_results()     # tableau de bord à l'écran
a.save("results/analysis")  # PNG, metrics.csv, predictions.csv



