from typing import Any, Dict, Union

from transformers import BartConfig as STAConfig

from .models import STAForConditionalGeneration, STA_model


def build_config(config: Union[STAConfig, Dict[str, Any]]) -> STAConfig:
    if isinstance(config, STAConfig):
        return config
    if isinstance(config, dict):
        return STAConfig(**config)
    raise TypeError(f"Unsupported config type: {type(config)}")


def init_sta_model(config: Union[STAConfig, Dict[str, Any]]) -> STA_model:
    return STA_model(build_config(config))


def init_sta_for_conditional_generation(
    config: Union[STAConfig, Dict[str, Any]]
) -> STAForConditionalGeneration:
    return STAForConditionalGeneration(build_config(config))
