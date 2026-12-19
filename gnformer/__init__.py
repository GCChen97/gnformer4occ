from .config import load_config, save_config



def build_model(config, **injected):
    """Build from a model mapping (the `model` section of an experiment YAML)."""
    from . import models  # registers the built-in implementations
    from .registry import MODELS

    return MODELS.build(config, **injected)


def build_coordinate_sampler(config, **injected):
    """Build a coordinate sampler and inject DatasetSpec-derived fields."""
    from . import data  # registers the built-in implementations
    from .registry import COORDINATE_SAMPLERS

    return COORDINATE_SAMPLERS.build(config, **injected)


def build_dataset(config, **injected):
    """Build a registered dataset adapter."""
    from . import data  # registers the built-in implementations
    from .registry import DATASETS

    return DATASETS.build(config, **injected)


def build_loss(config, **injected):
    """Build a training criterion and inject DatasetSpec-derived fields."""
    from . import losses  # registers the built-in implementations
    from .registry import LOSSES

    return LOSSES.build(config, **injected)


__all__ = [
    "build_model",
    "build_dataset",
    "build_coordinate_sampler",
    "build_loss",
    "load_config",
    "save_config",
]
