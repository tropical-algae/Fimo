from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, model_validator


class ModelConfig(BaseModel):
    vocab_size: int = 32768
    hidden_size: int = 1024
    num_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    intermediate_size: int = 2816
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    attention_impl: Literal["reference", "sdpa"] = "sdpa"

    @model_validator(mode="after")
    def validate_model_param(self) -> "ModelConfig":
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")

        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")

        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        return self

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads


# @dataclass
# class ModelConfig:
#     vocab_size: int = 32768

#     hidden_size: int = 1024
#     num_layers: int = 24

#     num_attention_heads: int = 16
#     num_key_value_heads: int = 4

#     intermediate_size: int = 2816

#     max_seq_len: int = 2048

#     rope_theta: float = 10000.0
#     rms_norm_eps: float = 1e-6

#     tie_word_embeddings: bool = True

#     attention_impl: Literal["reference", "sdpa"] = "sdpa"

#     def __post_init__(self) -> None:
#         if self.hidden_size % self.num_attention_heads != 0:
#             raise ValueError(
#                 "hidden_size must be divisible by num_attention_heads"
#             )

#         if self.num_attention_heads % self.num_key_value_heads != 0:
#             raise ValueError(
#                 "num_attention_heads must be divisible by num_key_value_heads"
#             )

#         if self.head_dim % 2 != 0:
#             raise ValueError(
#                 "head_dim must be even for RoPE"
#             )

#     @property
#     def head_dim(self) -> int:
#         return self.hidden_size // self.num_attention_heads

#     @property
#     def num_key_value_groups(self) -> int:
#         return self.num_attention_heads // self.num_key_value_heads
