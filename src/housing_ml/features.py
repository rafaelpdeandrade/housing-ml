""" Esteira de processamento de dados 'numéricos' e 'categóricos'.

- to_frame: obtém dados em JSON (vindo de APIs), validação e posicionamento das colunas.
obs: algoritmos de ML necessitam estritamente de colunas em posições corretas (são treinados em matrizes) """

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Features numéricas
NUMERIC_FEATURES = [
    "area_m2", "lot_size_m2", "bedrooms", "bathrooms", "floors", "garage_spots", "age_years", "renovation_year", "distance_center_km",
    "distance_subway_km", "crime_index", "school_score", "has_pool", "has_elevator", "latitude", "longitude"] # fmt: skip

# Features categóricas
CATEGORICAL_FEATURES = ["neighborhood", "property_type", "heating", "condition"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"

# Funções
def build_preprocess() -> ColumnTransformer:
    """ Sequência de etapas para transformar dados numéricos e categóricos """

    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),   # add_indicator=True: cria colunas binárias para evidenciar onde havia dados NaN
        ("scaler", StandardScaler())
    ])

    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))                 # handle_unknown="ignore": não gera erro ao encontrar categorias desconhecidas em novos dados
    ])

    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES)
    ])

def to_frame(records: list[dict]) -> pd.DataFrame:
    """ Converte registros (ex: payload de API) em um DataFrame esperado pelo Pipeline.
    obs: converte 'null' e 'None' em NaN (padrão do scikit-learn) """

    df = pd.DataFrame(records, columns=FEATURES)
    df[NUMERIC_FEATURES] = df[NUMERIC_FEATURES].astype(float)
    cats = df[CATEGORICAL_FEATURES].astype(object)
    df[CATEGORICAL_FEATURES] = cats.where(cats.notna(), np.nan)     # true: manter os dados ; false: preencher com NaN (np.nan)

    return df
