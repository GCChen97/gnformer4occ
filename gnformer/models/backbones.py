"""Adapters that expose selected feature layers of pretrained backbones."""
from abc import ABC, abstractmethod
from torch import nn



class BaseWrapper(nn.Module, ABC):
    def __init__(self, module, layers):
        super().__init__()

        self.module = module
        self.layers = tuple(layers)

        if (not self.layers or len(set(self.layers)) != len(self.layers)
                or any(type(index) is not int or index < 0 for index in self.layers)):
            raise ValueError("layers must contain distinct nonnegative layer indices")


    @abstractmethod
    def forward(self, images):
        """Return a list in configured layer order, each [B, V*P, C]."""
