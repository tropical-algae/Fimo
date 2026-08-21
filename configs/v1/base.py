from pydantic import Field
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

from configs.v1.log import LoggerConfig
from configs.v1.model import ModelConfig
from configs.v1.trainer import TrainConfig

CONFIG_FILE = "config.yaml"
ENV_FILE = ".env"


class Setting(BaseSettings):
    project: str = Field(default="fimo")
    version: str = Field(default="v1-2.9b")

    log: LoggerConfig = Field(default_factory=LoggerConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        case_sensitive=True,
        extra="ignore",
        env_nested_delimiter="__",
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_settings = YamlConfigSettingsSource(
            settings_cls=settings_cls, yaml_file=CONFIG_FILE, yaml_file_encoding="utf-8"
        )
        return init_settings, yaml_settings, env_settings, dotenv_settings, file_secret_settings


settings = Setting()
