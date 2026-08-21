from __future__ import annotations

import contextlib
from pathlib import Path
import random
import time
from torch.nn import Module
from tqdm import tqdm

import numpy as np
import torch
import torch.distributed as dist
import wandb

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from configs.v1.base import Setting
from core.v1.checkpoint import get_project_version, load_checkpoint, load_checkpoint_temp, load_training_state, save_checkpoint, unwrap_model
from core.v1.data.dataloader import build_dataloaders
from core.v1.distributed import is_main_process,  reduce_sum
from core.v1.optimizer import build_optimizer
from core.v1.scheduler import WarmupCosineScheduler
from utils.logging import log_info


class Trainer:
    def __init__(
        self,
        module: type[Module],
        config: Setting,
        device: torch.device,
        rank: int,
        local_rank: int,
        world_size: int,
        resume_from: str | None = None,
    ):
        state: dict | None = None
        self.step = 0
        self.tokens_seen = 0

        self.epoch = 0
        self.batch_in_epoch = 0
        self.config = config

        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = device

        if resume_from is not None:
            state = load_checkpoint(checkpoint_dir=resume_from, rank=self.rank)
            self.project_version = Path(resume_from).name
            self.checkpoint = resume_from
            self.step = state.get("step", 0)
            self.epoch = state.get("epoch", 0)
            self.tokens_seen = state.get("tokens_seen", 0)
            self.batch_in_epoch = state.get("batch_in_epoch", 0)
            self.config = Setting.model_validate_json(state.get("config", config.model_dump_json()))
        else:
            self._set_seed(self.config.train.seed + rank)
            self.project_version = get_project_version(self.config.version)
            self.checkpoint = Path(self.config.train.checkpoint_dir) / self.project_version

        self.model = module(self.config.model).to(device)
        self.optimizer = build_optimizer(
            self.model,
            learning_rate=self.config.train.learning_rate,
            weight_decay=self.config.train.weight_decay,
            betas=(self.config.train.beta1, self.config.train.beta2),
            eps=self.config.train.eps,
        )
        self.scheduler = WarmupCosineScheduler(
            optimizer=self.optimizer,
            max_lr=self.config.train.learning_rate,
            min_lr=self.config.train.min_learning_rate,
            warmup_steps=self.config.train.warmup_steps,
            max_steps=self.config.train.max_steps,
        )
        self.train_loader, self.eval_loader = build_dataloaders(
            data_dir=self.config.train.dataset_dir,
            seq_len=self.config.model.max_seq_len,
            micro_batch_size=self.config.train.micro_batch_size,
            rank=rank,
            world_size=world_size,
            num_workers=4,
            seed=self.config.train.seed,
        )
        if state:
            load_training_state(
                state=state,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
            )

        if self.world_size > 1:
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
                find_unused_parameters=False,
            )

        if is_main_process():
            wandb.init(
                project=self.config.project,
                name=self.project_version,
                dir=self.config.log.root / "wandb",
                config=vars(self.config.train),
            )

    def _set_seed(self, seed: int):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

    def _set_sampler_epoch(self, epoch: int):
        sampler = self.train_loader.sampler
        if isinstance(sampler, DistributedSampler):
            sampler.set_epoch(epoch)

    def _build_train_iterator(self):
        self._set_sampler_epoch(self.epoch)
        iterator = iter(self.train_loader)
        for _ in range(self.batch_in_epoch):
            try:
                next(iterator)
            except StopIteration:
                break
        return iterator

    def _next_batch(self, iterator):
        try:
            batch = next(iterator)
        except StopIteration:
            self.epoch += 1
            self.batch_in_epoch = 0

            self._set_sampler_epoch(self.epoch)
            iterator = iter(self.train_loader)
            batch = next(iterator)

        self.batch_in_epoch += 1
        return batch, iterator

    def _move_batch(self, batch):
        input_ids = batch["input_ids"].to(self.device, non_blocking=True)
        labels = batch.get("labels", batch["input_ids"]).to(self.device, non_blocking=True)
        return input_ids, labels

    @torch.no_grad()
    def evaluate(self):
        if self.eval_loader is None:
            return None

        self.model.eval()

        total_loss = torch.zeros((), device=self.device, dtype=torch.float64)
        total_tokens = torch.zeros((), device=self.device, dtype=torch.long)

        for batch_idx, batch in enumerate(self.eval_loader):
            if (
                self.config.train.max_eval_batches is not None
                and batch_idx >= self.config.train.max_eval_batches
            ):
                break

            input_ids, labels = self._move_batch(batch)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = self.model(input_ids, labels=labels)

            valid_tokens = (labels[:, 1:] != -100).sum()
            total_loss += loss.double() * valid_tokens
            total_tokens += valid_tokens

        total_loss = reduce_sum(total_loss)
        total_tokens = reduce_sum(total_tokens)
        mean_loss = (total_loss / total_tokens)
        perplexity = torch.exp(mean_loss)

        result = {
            "val/loss": mean_loss.item(),
            "val/perplexity": perplexity.item(),
        }

        self.model.train()
        return result

    def train(self):
        log_info(f"------------------------------------")
        log_info(f"Start Training with Config: {self.config.train.__dict__}")
        log_info(f"------------------------------------")

        self.model.train()

        self.optimizer.zero_grad(set_to_none=True)
        train_iterator = self._build_train_iterator()
        interval_start_time = time.perf_counter()
        interval_tokens = 0

        progress_bar = tqdm(
            total=self.config.train.max_steps * self.config.train.gradient_accumulation_steps,
            initial=self.step * self.config.train.gradient_accumulation_steps,
            desc="Training",
            disable=not is_main_process(),
            dynamic_ncols=True,
        )

        try:
            while (self.step < self.config.train.max_steps):
                accumulated_loss = torch.zeros((), device=self.device)

                # Gradient accumulation
                for micro_step in range(self.config.train.gradient_accumulation_steps):
                    batch, train_iterator = self._next_batch(train_iterator)

                    input_ids, labels = self._move_batch(batch)
                    is_last_micro_step = micro_step == self.config.train.gradient_accumulation_steps - 1
                    sync_context = (
                        self.model.no_sync()
                        if isinstance(self.model, DDP) and not is_last_micro_step else
                        contextlib.nullcontext()
                    )
                    # 多卡训练时，除了最后一次以外，其余都不进行梯度同步。（backward会触发多卡的梯度同步，但是不step不需要同步）
                    with sync_context:
                        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                            _, loss = self.model(input_ids, labels=labels)
                            scaled_loss = loss / self.config.train.gradient_accumulation_steps
                        scaled_loss.backward()

                    accumulated_loss += loss.detach()
                    local_tokens = input_ids.numel()
                    global_tokens = local_tokens * self.world_size
                    interval_tokens += global_tokens
                    self.tokens_seen += global_tokens
                    progress_bar.update(1)

                grad_norm = (
                    torch.nn.utils
                    .clip_grad_norm_(
                        self.model.parameters(),
                        max_norm=self.config.train.grad_clip
                    )
                )
                current_lr = self.scheduler.get_last_lr()

                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.step += 1

                if self.step % self.config.train.log_interval == 0:

                    torch.cuda.synchronize()
                    now = time.perf_counter()

                    elapsed = now - interval_start_time
                    tokens_per_second = interval_tokens / elapsed
                    mean_train_loss = accumulated_loss / self.config.train.gradient_accumulation_steps

                    if dist.is_initialized():
                        dist.all_reduce(mean_train_loss, op=dist.ReduceOp.SUM)
                        mean_train_loss /= self.world_size

                    values = {
                        "train/loss": mean_train_loss.item(),
                        "train/lr": current_lr,
                        "train/grad_norm": float(grad_norm),
                        "train/tokens_seen": self.tokens_seen,
                        "perf/tokens_per_sec": tokens_per_second,
                    }

                    if is_main_process():
                        log = " | ".join(f"{key}={value}" for key, value in values.items())
                        log_info(log, file_only=True)
                        progress_bar.set_postfix(**values)
                        wandb.log(values, step=self.step)

                    interval_start_time = time.perf_counter()
                    interval_tokens = 0

                if (
                    self.eval_loader is not None
                    and self.step % self.config.train.eval_interval == 0
                ):
                    metrics = self.evaluate()
                    if metrics is not None and is_main_process():
                        wandb.log(metrics, step=self.step)
                        log_info(f"[validation] step={self.step} loss={metrics['val/loss']:.4f} ppl={metrics['val/perplexity']:.2f}")

                if self.step % self.config.train.checkpoint_interval == 0:
                    save_checkpoint(
                        config=self.config,
                        checkpoint_root=self.checkpoint,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        step=self.step,
                        tokens_seen=self.tokens_seen,
                        epoch=self.epoch,
                        batch_in_epoch=self.batch_in_epoch,
                        rank=self.rank,
                    )

            save_checkpoint(
                config=self.config,
                checkpoint_root=self.checkpoint,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                step=self.step,
                tokens_seen=self.tokens_seen,
                epoch=self.epoch,
                batch_in_epoch=self.batch_in_epoch,
                rank=self.rank,
            )
        finally:
            progress_bar.close()
            if is_main_process():
                wandb.finish()
