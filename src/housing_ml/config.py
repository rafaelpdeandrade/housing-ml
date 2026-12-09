from functools import lru_cache
from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """ Configurações do projeto. Só descreve valores: não cria pastas nem altera o ambiente. """

    # Configurações do Pydantic: 'model_config' é uma palavra RESERVADA
    model_config = SettingsConfigDict(env_prefix="HOUSING_", env_file=".env", extra="ignore")

    # Diretórios / Arquivos
    BASE_PATH: Path = Path(__file__).resolve().parents[2]    # raiz do projeto -> parent[0][1][2]
    DATA_PATH: Path = BASE_PATH / "data" / "raw" / "housing.csv"
    ARTIFACTS_DIR: Path = BASE_PATH / "artifacts"

    # Parâmetros do modelo
    TEST_SIZE: float = 0.2
    CV_FOLDS: int = 5
    RANDOM_STATE: int = 42

    # Parâmetros do Logger
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    LOG_FORMAT: Literal["text", "json"] = "text"
    LOG_FILE: Path | None = None

@lru_cache
def get_settings() -> Settings:
    return Settings()