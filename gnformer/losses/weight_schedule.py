"""Piecewise scalar factors for loss weights."""
import math



class WeightScheduler:
    def __init__(self, config):
        self.segments = tuple(config.get("segments", (config,)))

        if not self.segments:
            raise ValueError("loss weight schedule must have at least one segment")

        previous_end = 0

        for segment in self.segments:
            shape = segment["shape"]
            start = segment["start_step"]
            end = segment["end_step"]
            factors = (
                (segment["factor"],) if shape == "constant"
                else (segment["start_factor"], segment["end_factor"])
            )

            if (shape not in ("constant", "linear", "cosine")
                    or start < previous_end or end <= start
                    or not all(math.isfinite(value) and value >= 0 for value in factors)):
                raise ValueError("invalid loss weight schedule segment")

            previous_end = end


    def factor_at(self, step):
        factor = None

        for segment in self.segments:
            shape = segment["shape"]
            start = segment["start_step"]
            end = segment["end_step"]
            first = segment["factor"] if shape == "constant" else segment["start_factor"]
            last = segment["factor"] if shape == "constant" else segment["end_factor"]

            if step < start:

                return first if factor is None else factor

            if step < end:
                progress = (step - start) / (end - start)

                if shape == "cosine":
                    progress = (1 - math.cos(math.pi * progress)) / 2

                return first + progress * (last - first)

            factor = last

        return factor
