import json
import logging
from logging.config import dictConfig
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

# Identificador da requisição atual; "-" quando não há requisição (ex: treino)
request_id: ContextVar[str] = ContextVar("request_id", default="-")

TEXT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s | [%(request_id)s %(message)s]"

_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "request_id", "color_message"}

# ID da requisição
class RequestIdFilter(logging.Filter):
    """ Injeta o 'request_id' em todo log, sem que o código de negócio precise passá-lo. """

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id.get()
        return True

# Formato dos logs
class JsonFormatter(logging.Formatter):
    """ Uma linha JSON por log; campos passados em `extra=` viram chaves do JSON """

    converter = time.gmtime     # timestamps em UTC

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": self.formatTime(record, "%Y-%m-%d %H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": record.request_id,
            "message": record.getMessage()
        }
        # Adicionando informações extras
        payload.update({k: v for k, v in record.__dict__.items() if k not in _STANDARD_ATTRS})

        # Se houver exeção, captura o rastreamento completo
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False, default=str)


# Configurações do Logger
def setup_logging(level: str = "INFO", fmt: str = "text", log_file: Path | None = None) -> None:
    """ Configura o 'logging' da aplicação. Deve ser chamada uma vez por ponto de entrada. """

    formatter = "json" if fmt == "json" else "text"

    # Criano os Handlers
    handlers: dict[str, dict] = {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": formatter,
            "filters": ["request_id"]
        }
    }

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)  # criando o Diretorio

        handlers["file"] ={
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(log_file),
            "maxBytes": 5_000_000,
            "backupCount": 3,
            "encoding": "utf-8",
            "formatter": formatter,
            "filters": ["request_id"]
        }

    # Configuração padrão do Logging
    dictConfig({
        "version": 1,
        "disable_existing_loggers": False,                                  # mantém Loggers criado no início
        "filters": {"request_id": {"()": RequestIdFilter}},
        "formatters": {"text": {"format": TEXT_FORMAT},
                       "json": {"()": JsonFormatter}},
        "handlers": handlers,
        "root": {"level": level, "handlers": list(handlers)},
        "loggers":{
            "uvicorn": {"handlers": [], "level": level, "propagate": True}, # remove os handlers próprio e envia os registros ao Root
            "uvicorn.access": {"handlers": [], "propagate": False}          # progagate=False: silência o 'acess log' do unicorn
        }
    })  # fmt: skip     - instrui o Ruff a não reformatar esse trecho, preservando a disposição compacta

## Gerenciador de contexto
# atua com 'with' 
@contextmanager
def log_step(logger: logging.Logger, step: str) -> Iterator[None]:
    """ Loga início, fim e duração de uma etapa; em caso de erro, loga a stack trace. """

    logger.info("%s: iniciando", step)

    start = time.perf_counter()     # time preciso para cronometragem
    try:
        yield
    except Exception:
        logger.exception("%s: falhou após %.2fs", step, time.perf_counter() - start)
        raise

    duration = time.perf_counter() - start
    logger.info("%s: concluído em %.2fs", step, duration, extra={"step": step, "duration_s": round(duration, 3)})   # 'extra': dados para análise exploratória