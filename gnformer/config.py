from pathlib import Path
import yaml
from omegaconf import OmegaConf



def load_config(path, overrides=()):
    merged = OmegaConf.merge(OmegaConf.load(path), OmegaConf.from_dotlist(overrides))
    config = OmegaConf.to_container(merged, resolve=True)

    if not isinstance(config, dict):
        raise ValueError("YAML root must be a mapping")

    return config


def save_config(config, path):
    with Path(path).open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)
