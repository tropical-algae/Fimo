import math
from torch.optim import Optimizer


class WarmupCosineScheduler:
    def __init__(
        self,
        optimizer: Optimizer,
        max_lr: float,
        min_lr: float,
        warmup_steps: int,
        max_steps: int,
    ):
        if warmup_steps >= max_steps:
            raise ValueError("warmup_steps must be smaller than max_steps")

        self.optimizer = optimizer

        self.max_lr = max_lr
        self.min_lr = min_lr

        self.warmup_steps = warmup_steps
        self.max_steps = max_steps

        self.step_num = 0

        self._set_lr(
            self.get_lr(self.step_num)
        )

    def get_lr(self, step: int) -> float:

        # lr gradually increases from min to max durning warmup stage
        if step < self.warmup_steps:
            return (self.max_lr * (step + 1) / self.warmup_steps)

        if step >= self.max_steps - 1:
            return self.min_lr

        decay_steps = self.max_steps - self.warmup_steps - 1
        progress = (step - self.warmup_steps) / max(1, decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))

        return self.min_lr + cosine * (self.max_lr - self.min_lr)

    def _set_lr(self, lr: float):
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self):
        self.step_num += 1
        lr = self.get_lr(self.step_num)
        self._set_lr(lr)

    def get_last_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self):
        return {"step_num": self.step_num}

    def load_state_dict(self, state_dict):
        self.step_num = state_dict["step_num"]
        self._set_lr(self.get_lr(self.step_num))
