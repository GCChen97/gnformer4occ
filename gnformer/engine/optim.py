import math
import torch



def build_optimizer(model, config):
    config = dict(config)
    kind = config.pop("type", None)

    if kind != "AdamW":
        raise ValueError(f"Unknown optimizer type {kind!r}; choices: ['AdamW']")

    return build_adamw(model, **config)


def build_scheduler(optimizer, config):
    config = dict(config)
    kind = config.pop("type", None)

    if kind == "WarmupCosine":

        return build_warmup_cosine_scheduler(optimizer, **config)

    if kind == "WarmupConstant":

        return build_warmup_constant_scheduler(optimizer, **config)

    raise ValueError(f"Unknown scheduler type {kind!r}; choices: ['WarmupCosine', 'WarmupConstant']")


def build_adamw(model, lr, weight_decay=0.01, beta1=0.9, beta2=0.999,
                lr_multipliers=None, weight_decay_overrides=None):
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")

    lr_multipliers = lr_multipliers or {}
    weight_decay_overrides = weight_decay_overrides or {}
    if any(not math.isfinite(value) or value <= 0 for value in lr_multipliers.values()):
        raise ValueError("lr_multipliers must be finite and positive")

    prefixes = sorted(lr_multipliers, key=len, reverse=True)
    groups = {
        (1.0, weight_decay): {"params": [], "lr": lr, "weight_decay": weight_decay},
    }

    for multiplier in lr_multipliers.values():
        groups[(multiplier, weight_decay)] = {
            "params": [], "lr": lr * multiplier, "weight_decay": weight_decay,
        }

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        prefix = next((prefix for prefix in prefixes
                       if name == prefix or name.startswith(prefix + ".")), None)
        multiplier = 1.0 if prefix is None else lr_multipliers[prefix]
        decay = weight_decay_overrides.get(name, weight_decay)
        key = (multiplier, decay)

        if key not in groups:
            groups[key] = {
                "params": [],
                "lr": lr * multiplier,
                "weight_decay": decay,
            }

        groups[key]["params"].append(parameter)

    return torch.optim.AdamW(
        [group for group in groups.values() if group["params"]],
        weight_decay=weight_decay,
        betas=(beta1, beta2),
    )


def build_warmup_cosine_scheduler(optimizer, total_steps, warmup_steps=0,
                                  minimum_factor=0.1):
    if type(total_steps) is not int or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")

    if type(warmup_steps) is not int or not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps must be in [0,total_steps)")

    if not math.isfinite(minimum_factor) or not 0 <= minimum_factor <= 1:
        raise ValueError("minimum_factor must be in [0,1]")

    def factor(step):
        if warmup_steps and step < warmup_steps:

            return (step + 1) / warmup_steps

        progress = (step - warmup_steps) / max(total_steps - warmup_steps - 1, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return minimum_factor + (1.0 - minimum_factor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def build_warmup_constant_scheduler(optimizer, total_steps, warmup_steps=0):
    if type(total_steps) is not int or total_steps <= 0:
        raise ValueError("total_steps must be a positive integer")

    if type(warmup_steps) is not int or not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps must be in [0,total_steps)")

    def factor(step):
        # Match the reference scheduler, including its initial zero learning rate.

        return step / warmup_steps if step < warmup_steps else 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
