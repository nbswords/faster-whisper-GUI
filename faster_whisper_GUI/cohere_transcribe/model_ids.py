# coding:utf-8
"""Which model names and folders belong to the Cohere Transcribe backend."""

import json
import os

# Transformers-format repos; the -vllm variants only serve through vLLM.
COHERE_MODEL_NAMES = [
    "CohereLabs/cohere-transcribe-2.0",
    "CohereLabs/cohere-transcribe-2.0-nano",
]

COHERE_REPO_PREFIX = "coherelabs/cohere-transcribe"
COHERE_CONFIG_MARKER = "cohere"

SUPPORTED_LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")


def is_cohere_model(model_name_or_path: str) -> bool:
    if os.path.isdir(model_name_or_path):
        return _local_config_is_cohere(model_name_or_path)
    return model_name_or_path.strip().lower().startswith(COHERE_REPO_PREFIX)


def _local_config_is_cohere(model_dir: str) -> bool:
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        return False
    with open(config_path, encoding="utf8") as config_file:
        model_type = str(json.load(config_file).get("model_type", ""))
    return COHERE_CONFIG_MARKER in model_type.lower()
