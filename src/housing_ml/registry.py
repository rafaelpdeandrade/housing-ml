import json
import logging
from dataclasses import dataclass
from pathlib import Path
import joblib

logger = logging.getLogger(__name__)

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"

@dataclass
class ModelArtifacts(fronze=True):
    model: object
    metadata: dict

def save_artifact(model, metadata: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)    # quem grava é quem cria

    joblib.dump(value=model, filename=directory / MODEL_FILE)               # exportando o modelo
    (directory / METADATA_FILE).write_text(json.dumps(metadata, indent=2))  # exportando os metadados

    logger.info("Artefato salvo em %s (versão %s)", directory, metadata["version"])


def load_artifact(directory: Path) -> ModelArtifacts:
    # Modelo
    model_path = directory / MODEL_FILE
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo não encontrado em '{model_path}'. Rode o treino primeiro")

    # Metadados
    metadata = json.loads((directory / METADATA_FILE).read_text())
    logger.info("Artefato carregado de %s (versão %s)", directory, metadata["version"])

    return ModelArtifacts(model=joblib.load(model_path), metadata=metadata)
    