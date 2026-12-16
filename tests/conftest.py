""" Centraliza e compartilha fixtures, hooks e plugins entre vários arquivos de teste no pytest
sem a necessidade de importá-los manualmente """

import logging

import numpy as np
import pandas as pd
import pytest

from housing_ml.config import Settings, get_settings
from housing_ml.registry import save_artifact
from housing_ml.train import train_model


# Exemplo de payload na API
SAMPLE_PAYLOAD = {
    "area_m2": 85, "lot_size_m2": 120, "bedrooms": 3, "bathrooms": 2, "floors": 1,
    "garage_spots": 1, "age_years": 12, "distance_center_km": 4.5, "distance_subway_km": 1.2,
    "has_pool": False, "has_elevator": True, "latitude": -18.9, "longitude": -48.3,
    "neighborhood": "n1", "property_type": "apartment"
}  # fmt: skip


# Criar dados sintéticos
def make_frame(n: int = 500, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "area_m2": rng.uniform(30, 300, n),
        "lot_size_m2": rng.uniform(0, 500, n),
        "bedrooms": rng.integers(1, 6, n),
        "bathrooms": rng.integers(1, 4, n),
        "floors": rng.integers(1, 3, n),
        "garage_spots": rng.integers(0, 4, n),
        "age_years": rng.integers(0, 60, n),
        "renovation_year": np.where(rng.random(n) < 0.4, rng.integers(1990, 2024, n), np.nan),
        "distance_center_km": rng.uniform(0, 30, n),
        "distance_subway_km": rng.uniform(0, 10, n),
        "crime_index": rng.uniform(0, 100, n),
        "school_score": np.where(rng.random(n) < 0.05, np.nan, rng.uniform(0, 10, n)),
        "has_pool": rng.integers(0, 2, n),
        "has_elevator": rng.integers(0, 2, n),
        "latitude": rng.uniform(-19, -18, n),
        "longitude": rng.uniform(-49, -48, n),
        "neighborhood": rng.choice(["n1", "n2", "n3"], n),
        "property_type": rng.choice(["apartment", "house"], n),
        "heating": rng.choice(["gas", "electric", None], n),
        "condition": rng.choice(["good", "fair"], n),
    })  # fmt: skip
    df["price"] = np.exp(10 + 0.006 * df["area_m2"] + 0.1 * df["bedrooms"] + rng.normal(0, 0.1, n))
    
    return df

@pytest.fixture
def frame() -> pd.DataFrame:
    return make_frame()


@pytest.fixture
def artifacts_dir(tmp_path, monkeypatch, frame):
    monkeypatch.setenv("HOUSING_ARTIFACTS_DIR", str(tmp_path))
    get_settings.cache_clear()

    model, metadata = train_model(frame, Settings(ARTIFACTS_DIR=tmp_path, CV_FOLDS=3))
    save_artifact(model, metadata, tmp_path)
    yield tmp_path

    get_settings.cache_clear()


@pytest.fixture
def restore_logging():
    """ Evita que o setup_logging() de um teste vaze para os demais. """

    root = logging.getLogger()

    # Antes do teste
    handlers, level = root.handlers[:], root.level
    yield

    # Após o teste
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()         # encerra handlers novos

    root.handlers[:] = handlers
    root.setLevel(level)