from dataclasses import dataclass
import math
import torch
from ..registry import COORDINATE_SAMPLERS



@dataclass
class CoordinateSelection:
    indices: torch.Tensor
    statistics: dict[str, int]


def _optional_limit(name, value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{name} must be null or a non-negative integer")

    return value


def _sample_up_to(indices, limit, generator):
    if limit is None or indices.numel() <= limit:

        return indices

    order = torch.randperm(indices.numel(), device=indices.device, generator=generator)

    return indices[order[:limit]]


@COORDINATE_SAMPLERS.register
class CoveredSemanticSampler:
    """A negative ratio keeps all covered empty points regardless of the empty limits."""

    def __init__(self, ignore_idx, empty_to_object_ratio=1.0,
                 max_object_points=None, max_empty_points=None,
                 empty_without_object=True):
        if type(ignore_idx) is not int or ignore_idx < 2:
            raise ValueError("ignore_idx must be an integer >= 2")

        if not math.isfinite(empty_to_object_ratio):
            raise ValueError("empty_to_object_ratio must be finite")

        if type(empty_without_object) is not bool:
            raise TypeError("empty_without_object must be a boolean")

        self.ignore_idx = ignore_idx
        self.empty_to_object_ratio = empty_to_object_ratio
        self.max_object_points = _optional_limit("max_object_points", max_object_points)
        self.max_empty_points = _optional_limit("max_empty_points", max_empty_points)
        self.empty_without_object = empty_without_object


    def __call__(self, labels, covered_indices, *, generator=None):
        if labels.ndim != 1:
            raise ValueError("labels must have shape [N]")

        covered = covered_indices.unique()

        if covered.numel() and (covered.min() < 0 or covered.max() >= labels.shape[0]):
            raise ValueError("covered_indices contains an out-of-range point index")

        covered_labels = labels[covered]
        object_indices = covered[(covered_labels > 0) & (covered_labels < self.ignore_idx)]
        empty_indices = covered[covered_labels == 0]
        selected_object = _sample_up_to(object_indices, self.max_object_points, generator)

        if self.empty_to_object_ratio < 0:
            empty_budget = None
        elif selected_object.numel():
            empty_budget = int(round(self.empty_to_object_ratio * selected_object.numel()))

            if self.max_empty_points is not None:
                empty_budget = min(empty_budget, self.max_empty_points)
        elif self.empty_without_object:
            empty_budget = self.max_empty_points
        else:
            empty_budget = 0

        selected_empty = _sample_up_to(empty_indices, empty_budget, generator)
        selected = torch.cat((selected_object, selected_empty))

        return CoordinateSelection(
            indices=selected,
            statistics={
                "covered": covered.numel(),
                "covered_object": object_indices.numel(),
                "covered_empty": empty_indices.numel(),
                "selected_object": selected_object.numel(),
                "selected_empty": selected_empty.numel(),
            },
        )
