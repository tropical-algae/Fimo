
import torch

from configs.v1.base import Setting
from configs.v1.log import LoggerConfig
from configs.v1.model import ModelConfig
from configs.v1.trainer import TrainConfig
from core.v1.data.dataloader import build_dataloaders
from core.v1.data.fake.dataloader import build_dataloaders as fake_build_dataloaders
from core.v1.distributed import cleanup_distributed, setup_distributed
from core.v1.trainer import Trainer
from model.base import FimoLM
from utils.logging import configure_logging, log_info
from utils.tool import count_parameters


def init():
    logger_config = LoggerConfig()
    configure_logging(logger_config)


def debug():
    model_config = ModelConfig(
        vocab_size=256,
        hidden_size=128,
        num_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=352,
        max_seq_len=128,
        attention_impl="reference",
    )

    model = FimoLM(model_config)

    x = torch.randint(
        0,
        model_config.vocab_size,
        (2, 32),
    )

    logits, loss = model(
        x,
        labels=x,
    )

    log_info(logits.shape)
    log_info(loss)
    log_info(count_parameters(model))


def run_fakedata():
    rank, local_rank, world_size, device  = setup_distributed()
    model_config = ModelConfig(
        vocab_size=256,
        hidden_size=128,
        num_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=352,
        max_seq_len=128,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        attention_impl="sdpa",
    )
    
    train_config = TrainConfig(
        learning_rate=3e-4,
        min_learning_rate=3e-5,
        weight_decay=0.1,
        beta1=0.9,
        beta2=0.95,
        grad_clip=1.0,
        micro_batch_size=4,
        gradient_accumulation_steps=2,
        max_steps=100,
        warmup_steps=2,
        log_interval=1,
        eval_interval=10,
        checkpoint_interval=10,
        max_eval_batches=5,
        wandb_project="fmllm",
        wandb_run_name="debug-random-data",
    )

    train_loader, eval_loader = fake_build_dataloaders(
        rank=rank,
        world_size=world_size,
        vocab_size=model_config.vocab_size,
        seq_len=model_config.max_seq_len,
        micro_batch_size=train_config.micro_batch_size,
    )
    model = FimoLM(model_config)
    trainer = Trainer(
        module=model,
        train_loader=train_loader,
        eval_loader=eval_loader,
        train_config=train_config,
        device=device,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        resume_from=None,
    )

    try:
        trainer.train()

    finally:
        cleanup_distributed()


def run():
    
    rank, local_rank, world_size, device  = setup_distributed()

    # model_config = ModelConfig(
    #     vocab_size=50257,
    #     hidden_size=1024,
    #     num_layers=24,
    #     num_attention_heads=16,
    #     num_key_value_heads=4,
    #     intermediate_size=2816,
    #     max_seq_len=2048,
    #     rope_theta=10000.0,
    #     rms_norm_eps=1e-6,
    #     tie_word_embeddings=True,
    #     attention_impl="sdpa",
    # )

    # train_config = TrainConfig(
    #     learning_rate=3e-4,
    #     min_learning_rate=3e-5,
    #     weight_decay=0.1,
    #     beta1=0.9,
    #     beta2=0.95,
    #     grad_clip=1.0,
    #     micro_batch_size=8,
    #     gradient_accumulation_steps=32,
    #     max_steps=5800,
    #     warmup_steps=100,
    #     log_interval=10,
    #     eval_interval=200,
    #     checkpoint_interval=500,
    #     wandb_project="fmllm",
    #     wandb_run_name="llm-v0-320m",
    # )
    
    config = Setting(
        model=ModelConfig(
            vocab_size=50257,
            hidden_size=2560,
            num_layers=32,
            num_attention_heads=20,
            num_key_value_heads=5,
            intermediate_size=6912,
            max_seq_len=2048,
            rope_theta=10000.0,
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
            attention_impl="sdpa",
        ),
        train=TrainConfig(
            learning_rate=3e-4,
            min_learning_rate=3e-5,
            weight_decay=0.1,
            beta1=0.9,
            beta2=0.95,
            grad_clip=1.0,
            micro_batch_size=2,
            gradient_accumulation_steps=32,
            max_steps=100000,
            warmup_steps=2000,
            log_interval=10,
            eval_interval=200,
            checkpoint_interval=500,
            wandb_project="fmllm",
            wandb_run_name="llm-v0-2.9b",
        )
    )
    trainer = Trainer(
        module=FimoLM,
        config=config,
        device=device,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        resume_from=None,
    )

    try:
        trainer.train()

    finally:
        cleanup_distributed()



if __name__ == "__main__":
    init()
    # debug()
    run()


