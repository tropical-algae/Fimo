from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel


class LoggerConfig(BaseModel):
    root: Path = Path(".log")
    level: str = "INFO"
    file_encoding: str = "utf-8"
    file_output: bool = True


# @dataclass
# class LoggerConfig:
#     log_root: Path = Path(".log")
#     log_level: str = "INFO"
#     log_file_encoding: str = "utf-8"
#     log_file_output: bool = True
