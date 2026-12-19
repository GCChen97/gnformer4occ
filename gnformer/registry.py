"""Small, explicit registries. Importing configuration does not import torch."""
from collections.abc import Mapping
from copy import deepcopy
import inspect



class Registry:
    def __init__(self, name):
        self.name = name
        self._entries = {}


    def register(self, cls=None, *, name=None):
        def decorator(target):
            key = name or target.__name__

            if key in self._entries:
                raise ValueError(f"Duplicate {self.name} registration: {key}")

            self._entries[key] = target

            return target

        return decorator(cls) if cls is not None else decorator


    def build(self, config, **injected):
        if not isinstance(config, Mapping):
            raise TypeError(f"{self.name} config must be a mapping")

        kwargs = deepcopy(dict(config))
        kind = kwargs.pop("type", None)

        if not isinstance(kind, str) or kind not in self._entries:
            raise ValueError(f"Unknown {self.name} type {kind!r}; choices: {sorted(self._entries)}")

        overlap = kwargs.keys() & injected.keys()

        if overlap:
            raise ValueError(f"{self.name}: derived fields cannot be overridden: {sorted(overlap)}")

        kwargs.update(injected)
        target = self._entries[kind]

        try:
            inspect.signature(target).bind(**kwargs)
        except TypeError as exc:
            raise ValueError(f"Invalid {self.name} config for {kind}: {exc}") from exc

        return target(**kwargs)


MODELS = Registry("model")
ENCODERS = Registry("encoder")
INITIALIZERS = Registry("initializer")
POSITION_ENCODINGS = Registry("position encoding")
DATASETS = Registry("dataset")
COORDINATE_SAMPLERS = Registry("coordinate sampler")
LOSSES = Registry("loss")
TRAINERS = Registry("trainer")
