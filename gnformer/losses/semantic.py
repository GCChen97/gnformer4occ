import torch
from torch.nn import functional as F

from .base import WeightedLoss



class SemanticCrossEntropy(WeightedLoss):
    def __init__(self, num_classes, ignore_idx, class_weights=None,
                 weight=1.0, schedule=None, do_log=False):
        super().__init__(weight, schedule, do_log)

        if type(num_classes) is not int or num_classes < 2:
            raise ValueError("num_classes must be an integer >= 2")

        if type(ignore_idx) is not int or not 0 <= ignore_idx < num_classes:
            raise ValueError("ignore_idx must index one of the model output channels")

        weights = None if class_weights is None else torch.as_tensor(class_weights, dtype=torch.float32)

        if weights is not None and weights.shape != (num_classes,):
            raise ValueError(f"class_weights must contain {num_classes} values")

        self.num_classes = num_classes
        self.ignore_idx = ignore_idx
        self.register_buffer("class_weights", weights)


    def zero_loss(self, logits, labels):
        return sum((value.sum() * 0 for value in logits), logits[0].new_zeros(()))


    def forward(self, logits, labels):
        if len(logits) != len(labels) or not logits:
            raise ValueError("logits and labels must be equally sized non-empty lists")

        losses = []

        for sample_logits, sample_labels in zip(logits, labels):
            if sample_logits.ndim != 2 or sample_logits.shape[-1] != self.num_classes:
                raise ValueError(f"logits entries must have shape [N,{self.num_classes}]")

            if sample_labels.ndim != 1 or sample_labels.shape[0] != sample_logits.shape[0]:
                raise ValueError("labels entries must match logits")

            valid = sample_labels != self.ignore_idx

            if not valid.any():
                sample_loss = sample_logits.sum() * 0.0
            else:
                sample_loss = F.cross_entropy(
                    sample_logits.float(),
                    sample_labels,
                    weight=self.class_weights,
                    ignore_index=self.ignore_idx,
                )

            losses.append(sample_loss)

        return torch.stack(losses).mean()
