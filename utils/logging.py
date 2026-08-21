import logging
import sys
from pathlib import Path
from types import FrameType
from loguru import logger

from configs.v1.log import LoggerConfig



class InterceptHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = str(record.levelno)
        frame: FrameType | None = logging.currentframe()
        depth = 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1
        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def configure_logging(config: LoggerConfig) -> None:
    """Configure Loguru explicitly during process startup, without import side effects."""
    logger.remove()
    logger.add(
        sys.stdout,
        level=config.level,
        colorize=True,
        enqueue=True,
        filter=lambda record: not record["extra"].get("file_only", False),
        format=(
            "<green>{time:YYYYMMDD HH:mm:ss}</green> | {process.name} | "
            "{thread.name} | <cyan>{module}</cyan>.<cyan>{function}</cyan>:"
            "<cyan>{line}</cyan> | <level>{level}</level>: <level>{message}</level>"
        ),
    )
    if config.file_output:
        log_path = Path(config.root) / f"fmllm.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.add(
            log_path,
            format=(
                "{time:YYYYMMDD HH:mm:ss} - {process.name} | {thread.name} | "
                "{module}.{function}:{line} - {level} - {message}"
            ),
            encoding=config.file_encoding,
            retention="12 week",
            rotation="1 week",
            compression="zip",
            backtrace=True,
            diagnose=True,
            enqueue=True,
        )


def intercept_std_logging(config: LoggerConfig) -> None:
    configure_logging(config)
    handler = InterceptHandler()
    logging.basicConfig(handlers=[handler], level=config.level, force=True)
    logger_names = ["uvicorn.asgi", "uvicorn.access", "uvicorn"]
    for logger_name in logger_names:
        std_logger = logging.getLogger(logger_name)
        std_logger.handlers = [handler]
        std_logger.setLevel(config.level)


def log_info(message: str, file_only: bool = False):
    if file_only:
        logger.opt(depth=1).bind(file_only=True).info(message)
    else:
        logger.opt(depth=1).info(message)


def log_debug(message: str, file_only: bool = False):
    if file_only:
        logger.opt(depth=1).bind(file_only=True).debug(message)
    else:
        logger.opt(depth=1).debug(message)


def log_warning(message: str, file_only: bool = False):
    if file_only:
        logger.opt(depth=1).bind(file_only=True).warning(message)
    else:
        logger.opt(depth=1).warning(message)

