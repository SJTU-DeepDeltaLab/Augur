"""Learning-rate schedule: linear warm-up, constant, then linear decay to zero."""


def learning_rate_factor(step, warmup, cool_from, cooldown):
    """Multiplier of the base LR at ``step`` (1-based): min(1, step / warmup) x clip((cool_from + cooldown - step) / cooldown, 0, 1)."""
    warm = min(1., step / max(1, warmup))
    cool = max(0., min(1., (cool_from + cooldown - step) / max(1, cooldown)))
    return warm * cool
