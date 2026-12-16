import logging
from datetime import UTC, datetime

import pandas as pd
import sklearn
from sklearn.model_selection import KFold, cross_validate, train_test_split

from housing_ml import __version__
from housing_ml.config import Settings, get_settings
from housing_ml.data import load_dataset
from housing_ml.evaluate import evaluate
from housing_ml.features import FEATURES, TARGET
from housing_ml.logging_config import setup_logging, log_step
from housing_ml.model import build_model
from housing_ml.registry import save_artifact

logger = logging.getLogger(__name__)

def new_version() -> str:
    return datetime.now(UTC).strftime("%Y%m%d%H%M%S")

def train_model(df: pd.DataFrame, settings: Settings, version: str | None = None):
    version = version or new_version()

    logger.info(
        "Parâmetros: test_size=%s, cv_folds=%s, random_state=%s", 
        settings.TEST_SIZE,
        settings.CV_FOLDS,
        settings.RANDOM_STATE
                )

    # Divisão dos dados em treino e teste
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df[TARGET], test_size=settings.TEST_SIZE, random_state=settings.RANDOM_STATE)
    logger.info("Split: treino=%d, teste=%d", len(X_train), len(X_test))

    # Validação cruzada apenas nos dados de treino
    with log_step(logger, "Validação cruzada"):
        cv = cross_validate(
            estimator = build_model(),
            X = X_train,
            y = y_train,
            cv = KFold(n_splits=settings.CV_FOLDS, shuffle=True, random_state = settings.RANDOM_STATE),
            scoring = {"rmse": "neg_root_mean_squared_error",
                       "r2": "r2"},
            n_jobs = -1     # usar o máximo de processos paralelos
        )

    cv_metrics = {
        "rmse_mean": float(-cv["test_rmse"].mean()),
        "rmse_std": float(cv["test_rmse"].std()),
        "r2_mean": float(cv["test_r2"].mean()),
        "r2-std": float(cv["test_r2"].std())
    }
    logger.info("Métricas CV: %s", cv_metrics)


    with log_step(logger, "Treino final"):
        model = build_model().fit(X_train, y_train)

    with log_step(logger, "Avaliação do treinamento"):
        test_metrics = evaluate(model=model, X=X_test, y=y_test)
    logger.info("Métricas de teste: %s", test_metrics)


    # Dicionário de Metadados
    metadata = {
        "version": version,
        "package_version": __version__,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(UTC).isoformat(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "features": FEATURES,
        "target": TARGET,
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics
    }

    return model, metadata

def main() -> None:
    settings = get_settings()
    version = new_version()
    run_dir = settings.ARTIFACTS_DIR / "runs" / version

    # Configuração do Logging: uma única vez no ponto de entrada
    setup_logging(level=settings.LOG_LEVEL, fmt=settings.LOG_FORMAT, log_file=run_dir / "train.log")
    logger.info("Treino iniciado (versão %s)", version)

    with log_step(logger, "Carga do dataset"):
        df = load_dataset(settings.DATA_PATH)

    model, metadata = train_model(df=df, settings=settings, version=version)

    with log_step(logger, "Salvando os artefatos"):
        save_artifact(model=model, metadata=metadata, directory=settings.ARTIFACTS_DIR)

    logger.info("Treino finalizado (versão %s)", version)


if __name__ == "__main__":
    main()