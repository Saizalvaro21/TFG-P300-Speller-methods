"""Global EEGNet fine-tuning for local GPU (no DataParallel).

Loads preprocessed epochs from cache (produced by preprocess_epochs.py),
pools all data, and fine-tunes with:
  - Gradient accumulation to simulate larger batch sizes
  - CosineAnnealingLR + EarlyStopping + periodic checkpoints
  - num_workers=2 (suited for 4-core machine)
  - No AMP (GTX 1070Ti is Pascal, no Tensor Cores)
"""

import csv
import json
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from eegnet_feature_extractor import (
    EEGNetv4, load_pretrained_eegnet,
)
from eegnet_finetune_utils import (
    StreamingEpochDataset, EarlyStopping, save_model_checkpoint,
)

ALL_STUDIES = [
    "StudyK", "StudyA", "StudyB", "StudyC", "StudyD", "StudyE",
    "StudyF", "StudyG", "StudyH", "StudyI", "StudyJ", "StudyL",
    "StudyN", "StudyO", "StudyQ", "StudyR", "StudyS1", "StudyS2",
]


def scan_npz_files(cache_dir, studies):
    """Scan cached .npz files and collect metadata without loading X arrays.

    Returns (paths, n_per_file, pos_per_file, n_chans, n_times).
    """
    paths = []
    n_per_file = []
    pos_per_file = []
    n_chans = n_times = None

    for study in studies:
        study_cache = Path(cache_dir) / study
        if not study_cache.exists():
            print(f"  Warning: cache not found for {study}")
            continue
        for npz_path in sorted(study_cache.glob("*.npz")):
            name = npz_path.stem
            parts = name.rsplit("_", 1)
            if len(parts) == 2 and parts[1] in ("train", "test"):
                data = np.load(npz_path)
                y = data["y"]
                if n_chans is None:
                    n_chans, n_times = data["X"].shape[1], data["X"].shape[2]
                paths.append(str(npz_path))
                n_per_file.append(len(y))
                pos_per_file.append(int(y.sum()))
                data.close()

    if not paths:
        raise RuntimeError("No cached data found.")

    total = sum(n_per_file)
    total_pos = sum(pos_per_file)
    print(f"  Found {len(paths)} files, {total:,} samples, pos-rate={total_pos/total:.4f}")
    return paths, n_per_file, pos_per_file, n_chans, n_times


def split_files(paths, n_per_file, pos_per_file, val_split=0.1, seed=42):
    """Split file list into train/val sets by sample count."""
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(paths))

    total = sum(n_per_file)
    val_target = int(total * val_split)

    val_idx, train_idx = [], []
    val_count = 0
    for i in indices:
        if val_count < val_target:
            val_idx.append(i)
            val_count += n_per_file[i]
        else:
            train_idx.append(i)

    train_paths = [paths[i] for i in train_idx]
    val_paths = [paths[i] for i in val_idx]
    n_train = sum(n_per_file[i] for i in train_idx)
    n_val = sum(n_per_file[i] for i in val_idx)
    train_pos = sum(pos_per_file[i] for i in train_idx)
    return train_paths, val_paths, n_train, n_val, train_pos


def finetune_global(model, train_loader, val_loader, n_train, n_val, config,
                    device, output_dir, csv_log_path, class_weights=None):
    """Fine-tune with gradient accumulation, CosineAnnealingLR, checkpointing."""
    model = model.to(device)

    batch_size = config.get("batch_size", 128)
    max_epochs = config.get("max_epochs", 50)
    lr = config.get("learning_rate", 5e-4)
    wd = config.get("weight_decay", 1e-4)
    patience = config.get("early_stopping_patience", 10)
    min_delta = config.get("early_stopping_min_delta", 1e-5)
    T_max = config.get("scheduler_T_max", max_epochs)
    min_lr = config.get("min_lr", 1e-6)
    ckpt_every = config.get("checkpoint_every", 5)
    log_every = config.get("log_every_n_batches", 50)
    accum_steps = config.get("gradient_accumulation_steps", 2)

    # Loss, optimizer, scheduler
    criterion = nn.NLLLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=min_lr)
    early_stop = EarlyStopping(patience=patience, min_delta=min_delta)

    # CSV log
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_file = open(csv_log_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr"])

    n_batches = (n_train + batch_size - 1) // batch_size
    print(f"  Training: {n_train:,} samples, ~{n_batches} batches/epoch")
    print(f"  Validation: {n_val:,} samples")
    print(f"  Gradient accumulation: {accum_steps} steps (effective batch={batch_size * accum_steps})")

    for epoch in range(1, max_epochs + 1):
        t_epoch = time.time()

        # --- Train ---
        model.train()
        running_loss, correct, total, batch_count = 0.0, 0, 0, 0
        optimizer.zero_grad()

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            out = model(X_batch)
            loss = criterion(out, y_batch) / accum_steps
            loss.backward()

            running_loss += loss.item() * accum_steps * len(y_batch)
            correct += (out.argmax(1) == y_batch).sum().item()
            total += len(y_batch)
            batch_count += 1

            if batch_count % accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            if batch_count % log_every == 0:
                print(f"    Epoch {epoch} batch {batch_count}: loss={running_loss/total:.4f}")

        # Final accumulation step if not divisible
        if batch_count % accum_steps != 0:
            optimizer.step()
            optimizer.zero_grad()

        train_loss = running_loss / total
        train_acc = correct / total

        # --- Validate ---
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                out = model(X_batch)
                loss = criterion(out, y_batch)
                val_loss += loss.item() * len(y_batch)
                val_correct += (out.argmax(1) == y_batch).sum().item()
                val_total += len(y_batch)

        val_loss /= val_total
        val_acc = val_correct / val_total
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t_epoch

        print(
            f"  Epoch {epoch:3d}/{max_epochs} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f} | "
            f"lr={current_lr:.2e} | {elapsed:.1f}s"
        )

        csv_writer.writerow([epoch, train_loss, train_acc, val_loss, val_acc, current_lr])
        csv_file.flush()

        scheduler.step()

        # Checkpoint every N epochs
        if epoch % ckpt_every == 0:
            ckpt_path = output_dir / f"checkpoint_epoch{epoch:03d}.pt"
            save_model_checkpoint(model, ckpt_path, {"epoch": epoch, "val_loss": val_loss})

        if early_stop.step(val_loss, model):
            print(f"  Early stopping at epoch {epoch}")
            break

    csv_file.close()
    early_stop.load_best(model)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser(description="Global EEGNet fine-tuning (local GPU)")
    ap.add_argument("--cache-dir", required=True,
                     help="Directory with cached preprocessed .npz files")
    ap.add_argument("--output-model", required=True,
                     help="Path for output model (e.g., models/eegnet_global.pt)")
    ap.add_argument("--config", type=str, default=None,
                     help="Path to JSON config file (reads 'global' and 'model' sections)")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--studies", nargs="*", default=None,
                     help="Subset of studies to use (default: all 18)")
    args = ap.parse_args()

    # Load config
    config = {}
    model_config = {}
    if args.config:
        with open(args.config) as f:
            full_config = json.load(f)
        config = full_config.get("global", full_config)
        model_config = full_config.get("model", {})

    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    print(f"Device: {device}")

    studies = args.studies or ALL_STUDIES
    cache_dir = Path(args.cache_dir)
    output_model = Path(args.output_model)
    output_dir = output_model.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Scan files (no bulk data loaded) ──
    print(f"\n{'='*60}\nScanning cached data\n{'='*60}")
    paths, n_per_file, pos_per_file, n_chans, n_times = scan_npz_files(cache_dir, studies)
    print(f"  Shape per epoch: ({n_chans} chans, {n_times} times)")

    val_split = config.get("val_split", 0.1)
    train_paths, val_paths, n_train, n_val, train_pos = split_files(
        paths, n_per_file, pos_per_file, val_split,
    )
    print(f"  Train: {n_train:,} samples ({len(train_paths)} files)")
    print(f"  Val:   {n_val:,} samples ({len(val_paths)} files)")

    # ── Streaming DataLoaders ──
    batch_size = config.get("batch_size", 128)
    num_workers = config.get("num_workers", 2)
    pin_memory = config.get("pin_memory", True)

    train_loader = DataLoader(
        StreamingEpochDataset(train_paths, shuffle=True),
        batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        StreamingEpochDataset(val_paths, shuffle=False),
        batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory,
    )

    # Class weights from label counts (no full array needed)
    train_neg = n_train - train_pos
    class_weights = torch.tensor(
        [n_train / (2 * train_neg), n_train / (2 * train_pos)],
        dtype=torch.float32, device=device,
    ) if config.get("use_class_weights", True) else None

    # ── Build model ──
    print(f"\n{'='*60}\nFine-tuning\n{'='*60}")
    pretrained = model_config.get("pretrained_model", "EEGNetv4_Lee2019_MI")
    model, _ = load_pretrained_eegnet(pretrained, n_chans, n_times)

    csv_log = output_dir / "training_log.csv"
    t0 = time.time()
    model = finetune_global(model, train_loader, val_loader, n_train, n_val,
                            config, device, output_dir, csv_log, class_weights)
    elapsed = time.time() - t0

    # Save final model
    pos_rate_train = train_pos / n_train if n_train else 0
    metadata = {
        "type": "eegnet_global_finetuned",
        "pretrained_base": pretrained,
        "n_chans": n_chans,
        "n_times": n_times,
        "feature_dim": 128,
        "n_studies": len(studies),
        "studies": studies,
        "n_train": n_train,
        "n_val": n_val,
        "pos_rate_train": pos_rate_train,
        "training_time_s": elapsed,
        "config": config,
    }
    save_model_checkpoint(model, output_model, metadata)

    print(f"\n{'='*60}")
    print(f"Global fine-tuning complete! ({elapsed:.0f}s)")
    print(f"  Model saved: {output_model}")
    print(f"  Training log: {csv_log}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
