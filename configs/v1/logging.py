from dataclasses import dataclass
from pathlib import Path



@dataclass
class LoggerConfig:
    log_root: Path = Path(".log")
    log_level: str = "INFO"
    log_file_encoding: str = "utf-8"
    log_file_output: bool = True
