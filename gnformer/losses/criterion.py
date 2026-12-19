from dataclasses import dataclass
import torch
from torch import nn
from ..registry import LOSSES
from .density import GaussianDensityNLL
from .semantic import SemanticCrossEntropy



@dataclass
class LossResult:
    total: torch.Tensor
    semantic_ce: torch.Tensor
    density_nll: torch.Tensor
    statistics: dict[str, torch.Tensor]


@LOSSES.register
class GNFieldCriterion(nn.Module):
    semantic_loss = SemanticCrossEntropy

    def __init__(self, num_classes, ignore_idx, class_weights=None,
                 semantic=None, density=None):
        super().__init__()

        self.semantic = self.semantic_loss(
            num_classes, ignore_idx, class_weights, **(semantic or {}),
        )

        self.density = GaussianDensityNLL(
            **{"weight": 0.2, **(density or {})},
        )

        if not (self.semantic.weight or self.density.weight):
            raise ValueError("at least one loss weight must be positive")


    def forward(self, semantic_logits, semantic_labels,
                density_aggregations, object_coordinates, means, scales,
                quaternions, generator=None, step=0):
        semantic_weight = self.semantic.weight_at(step)
        density_weight = self.density.weight_at(step)
        semantic_ce, semantic_contribution = self.semantic.evaluate(
            semantic_logits, semantic_labels, step=step,
        )
        density_terms, density_contribution = self.density.evaluate(
            density_aggregations, object_coordinates, means, scales,
            quaternions, generator, step=step,
        )
        density_nll, loss_volume, loss_sparse, loss_correction = density_terms
        total = semantic_contribution + density_contribution
        statistics = {
            "semantic_ce": semantic_ce.detach(),
            "density_nll": density_nll.detach(),
            "loss_volume": loss_volume.detach(),
            "loss_sparse": loss_sparse.detach(),
            "loss_correction": loss_correction.detach(),
            "weight_semantic": semantic_ce.new_tensor(semantic_weight),
            "weight_density": semantic_ce.new_tensor(density_weight),
            "total": total.detach(),
        }

        return LossResult(
            total=total,
            semantic_ce=semantic_ce,
            density_nll=density_nll,
            statistics=statistics,
        )
