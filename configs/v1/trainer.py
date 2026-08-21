from typing import Self

from pydantic import BaseModel, Field, model_validator


class TrainConfig(BaseModel):
    # optimization
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5

    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8

    grad_clip: float = 1.0

    # batch
    micro_batch_size: int = 8
    gradient_accumulation_steps: int = 8

    # schedule
    max_steps: int = 6000
    warmup_steps: int = 100

    # runtime
    seed: int = 42

    # logging / eval / ckpt
    log_interval: int = 10
    eval_interval: int = 200
    checkpoint_interval: int = 500

    max_eval_batches: int | None = 100

    checkpoint_dir: str = ".checkpoints"
    
    dataset_dir: str = ".data/fineweb_edu_10bt"



# from dataclasses import dataclass


# @dataclass
# class TrainConfig:
#     # optimization
#     learning_rate: float = 3e-4
#     min_learning_rate: float = 3e-5

#     weight_decay: float = 0.1
#     beta1: float = 0.9
#     beta2: float = 0.95
#     eps: float = 1e-8

#     grad_clip: float = 1.0

#     # batch
#     micro_batch_size: int = 8
#     gradient_accumulation_steps: int = 8

#     # schedule
#     max_steps: int = 6000
#     warmup_steps: int = 100

#     # runtime
#     seed: int = 42

#     # logging / eval / ckpt
#     log_interval: int = 10
#     eval_interval: int = 200
#     checkpoint_interval: int = 500

#     max_eval_batches: int | None = 100

#     checkpoint_dir: str = ".checkpoints"

#     wandb_project: str = "fmllm"
#     wandb_dir: str = ".wandb"
#     wandb_run_name: str | None = None
