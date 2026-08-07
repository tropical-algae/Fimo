from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import cast

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from huggingface_hub import snapshot_download
from tqdm import tqdm

from utils.logging import log_info


UINT16_MAX = np.iinfo(np.uint16).max


def resolve_fineweb_files() -> list[Path]:
    snapshot_dir = snapshot_download(
        repo_id="HuggingFaceFW/fineweb-edu",
        repo_type="dataset",
        allow_patterns=["sample/10BT/*.parquet"],
        local_files_only=True,
    )

    files = sorted(Path(snapshot_dir).glob("sample/10BT/*.parquet"))

    if not files:
        raise FileNotFoundError(
            "No FineWeb-Edu 10BT parquet files found "
            f"under {snapshot_dir}"
        )

    return files


def is_validation_document(
    document_id: str,
    val_ratio: float,
) -> bool:
    digest = hashlib.blake2b(
        document_id.encode("utf-8"),
        digest_size=8,
    ).digest()

    value = int.from_bytes(digest, byteorder="little", signed=False)
    threshold = int(val_ratio * (2**64))
    return value < threshold


def is_valid_document(
    text: str,
    min_chars: int,
) -> bool:
    if not text:
        return False
    if len(text) < min_chars:
        return False
    return True


def write_token_sequences(
    file_handle,
    sequences: list[list[int]],
    eos_token_id: int,
) -> int:
    total = 0

    for token_ids in sequences:
        n = len(token_ids) + 1

        arr = np.empty(n, dtype=np.uint16)
        if token_ids:
            arr[:-1] = token_ids
        arr[-1] = eos_token_id
        arr.tofile(file_handle)

        total += n

    return total


def preprocess_fineweb(
    output_dir: str | Path,
    val_ratio: float = 0.001,
    min_chars: int = 100,
    parquet_batch_size: int = 2048,
    tokenizer_threads: int = 8,
    max_documents: int | None = None,
) -> None:

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.bin"
    val_path = output_dir / "val.bin"
    metadata_path = output_dir / "metadata.json"

    # GPT-2 tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")
    eos_token_id = tokenizer.eot_token
    vocab_size = tokenizer.n_vocab

    log_info(f"[vocab_size]: {vocab_size} [EOS/EOT token id]: {eos_token_id}")

    if vocab_size - 1 > UINT16_MAX:
        raise ValueError(f"Tokenizer vocab size {vocab_size} cannot be represented by uint16")

    parquet_files = resolve_fineweb_files()

    log_info(f"Found {len(parquet_files)} parquet files")

    for path in parquet_files:
        log_info(path)


    train_documents = 0
    val_documents = 0

    train_tokens = 0
    val_tokens = 0

    skipped_documents = 0
    processed_documents = 0

    started_at = time.time()
    stop = False
    

    with (
        open(train_path, "wb") as train_file,
        open(val_path, "wb") as val_file,
    ):
        for parquet_path in parquet_files:

            if stop:
                break

            log_info(f"\nProcessing {parquet_path.name}")

            parquet = pq.ParquetFile(parquet_path)
            batches = parquet.iter_batches(
                batch_size=parquet_batch_size,
                columns=["id", "text"],
                use_threads=True,
            )

            for batch in tqdm(batches, desc=parquet_path.name):
                ids = batch.column("id").to_pylist()
                texts = batch.column("text").to_pylist()

                train_texts: list[str] = []
                val_texts: list[str] = []

                for doc_id, text in zip(ids, texts, strict=True):
                    if max_documents is not None and processed_documents >= max_documents:
                        stop = True
                        break

                    processed_documents += 1

                    if not isinstance(text, str):
                        skipped_documents += 1
                        continue

                    text = text.strip()

                    if not is_valid_document(text, min_chars=min_chars):
                        skipped_documents += 1
                        continue

                    doc_id = (
                        hashlib.blake2b(
                            text.encode("utf-8", errors="ignore"),
                            digest_size=16,
                        ).hexdigest()
                        if doc_id is None else str(doc_id)
                    )

                    if is_validation_document(doc_id, val_ratio):
                        val_texts.append(text)
                    else:
                        train_texts.append(text)

                if train_texts:
                    encoded_train = tokenizer.encode_ordinary_batch(
                        train_texts,
                        num_threads=tokenizer_threads,
                    )
                    train_tokens += write_token_sequences(
                        train_file, encoded_train, eos_token_id
                    )
                    train_documents += len(encoded_train)

                if val_texts:
                    encoded_val = tokenizer.encode_ordinary_batch(
                        val_texts,
                        num_threads=tokenizer_threads,
                    )
                    val_tokens += write_token_sequences(
                        val_file, encoded_val, eos_token_id,
                    )
                    val_documents += len(encoded_val)

                if stop:
                    break

    elapsed = time.time() - started_at

    metadata = {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "subset": "sample/10BT",
        "tokenizer": "tiktoken:gpt2",
        "vocab_size": vocab_size,
        "eos_token_id": eos_token_id,
        "storage_dtype": "uint16",
        "validation_ratio": val_ratio,
        "min_chars": min_chars,
        "train_documents": train_documents,
        "validation_documents": val_documents,
        "skipped_documents": skipped_documents,
        "processed_documents": processed_documents,
        "train_tokens": train_tokens,
        "validation_tokens": val_tokens,
        "total_tokens": train_tokens + val_tokens,
        "elapsed_seconds": elapsed,
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    log_info("------------------------------------")
    log_info("Preprocessing complete")
    log_info("------------------------------------")
    
    for k, v in metadata.items():
        log_info(f"{k}: {v}")

    log_info(f"Output: [{train_path}] [{val_path}] [{metadata_path}]")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.001)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--parquet-batch-size", type=int, default=2048)
    parser.add_argument("--tokenizer-threads", type=int, default=8)
    parser.add_argument("--max-documents", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    preprocess_fineweb(
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        min_chars=args.min_chars,
        parquet_batch_size=args.parquet_batch_size,
        tokenizer_threads=args.tokenizer_threads,
        max_documents=args.max_documents,
    )


if __name__ == "__main__":
    main()
