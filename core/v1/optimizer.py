from torch.nn import Module
from torch.optim import AdamW


def build_optimizer(
    model: Module,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> AdamW:

    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Linear / Embedding apply weight decay.
        if param.ndim >= 2:
            decay_params.append(param)

        # Norm scale etc.
        else:
            no_decay_params.append(param)

    optimizer_groups = [
        {
            "params": decay_params,
            "weight_decay": weight_decay,
        },
        {
            "params": no_decay_params,
            "weight_decay": 0.0,
        },
    ]

    optimizer = AdamW(
        optimizer_groups,
        lr=learning_rate,
        betas=betas,
        eps=eps,
    )

    return optimizer
