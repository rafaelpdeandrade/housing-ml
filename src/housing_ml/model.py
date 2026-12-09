import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from housing_ml.features import build_preprocess

def build_model() -> TransformedTargetRegressor:
    """ Regressão Linear no log do preço. Isso ajuda a linearizar relações exponenciais, reduzir assimetria de dados muito espalhados,
    estabiliza a variância dos erros e facilita na interpretação percentual. """

    pipeline = Pipeline([
        ("preprocess", build_preprocess()),
        ("regressor", LinearRegression())
    ])

    # TransformedTargetRegressor: aplica log no alvo antes do treino e reverte nas previsões
    return TransformedTargetRegressor(regressor=pipeline, func=np.log1p, inverse_func=np.expm1)