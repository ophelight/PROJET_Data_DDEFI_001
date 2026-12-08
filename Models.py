class Apollon:
    def __init__(self):
        self.model_list = ["ELASTICNET", "LGBM"]

    def optimize(self):



class LGBM_model(Apollon):
    HP = {
        "lr": 0.05,
        "max_depth": 5,
        "n_estimators": 100,
    }


class REGLIN(Apollon):
    HP = {"lambda": 1, "alpha": 0.1}
