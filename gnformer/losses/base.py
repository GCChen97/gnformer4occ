"""Base class for individually weighted loss terms."""
import math

import torch
from torch import nn

from .weight_schedule import WeightScheduler



class WeightedLoss(nn.Module):
    def __init__(self, weight=1.0, schedule=None, do_log=False):
        super().__init__()
        self.weight = float(weight)

        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("loss weight must be finite and non-negative")

        self.schedule = None if schedule is None else WeightScheduler(schedule)
        self.do_log = do_log


    def weight_at(self, step):
        factor = 1.0 if self.schedule is None else self.schedule.factor_at(step)

        return self.weight * factor


    def should_compute(self, step):
        return self.weight_at(step) > 0 or self.do_log


    def zero_loss(self, *args, **kwargs):
        raise NotImplementedError


    def evaluate(self, *args, step=0, **kwargs):
        weight = self.weight_at(step)

        if weight > 0:
            loss = self(*args, **kwargs)
            primary = loss[0] if isinstance(loss, tuple) else loss

            return loss, weight * primary

        zero = self.zero_loss(*args, **kwargs)

        if not self.do_log:
            primary = zero[0] if isinstance(zero, tuple) else zero

            return zero, primary

        with torch.no_grad():
            loss = self(*args, **kwargs)

        loss = (
            tuple(value.detach() for value in loss)
            if isinstance(loss, tuple) else loss.detach()
        )
        primary = zero[0] if isinstance(zero, tuple) else zero

        return loss, primary
