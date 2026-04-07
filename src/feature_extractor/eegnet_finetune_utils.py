import copy
import json
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, IterableDataset, WeightedRandomSampler


class EEGEpochDataset(Dataset):
    """Wraps (X, y) numpy arrays for PyTorch DataLoader."""

    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class StreamingEpochDataset(IterableDataset):
    """Memory-efficient Dataset that streams .npz files one at a time.

    Peak memory: one file (~50 MB as float32) instead of the full pooled
    dataset.  Handles multi-worker file partitioning internally.
    """

    def __init__(self, npz_paths, shuffle=True):
        self.paths = list(npz_paths)
        self.shuffle = shuffle

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            file_indices = list(range(len(self.paths)))
        else:
            per_worker = math.ceil(len(self.paths) / worker_info.num_workers)
            start = worker_info.id * per_worker
            end = min(start + per_worker, len(self.paths))
            file_indices = list(range(start, end))

        if self.shuffle:
            np.random.shuffle(file_indices)

        for fi in file_indices:
            data = np.load(self.paths[fi])
            X = data["X"].astype(np.float32)
            y = data["y"].astype(np.int64)
            data.close()

            indices = np.random.permutation(len(y)) if self.shuffle else np.arange(len(y))
            for i in indices:
                yield torch.from_numpy(X[i].copy()), torch.tensor(y[i])


def make_weighted_sampler(y):
    """Inverse class frequency WeightedRandomSampler for imbalanced P300 data."""
    classes, counts = np.unique(y, return_counts=True)
    weight_per_class = 1.0 / counts
    sample_weights = np.array([weight_per_class[c] for c in y])
    sample_weights = torch.from_numpy(sample_weights).double()
    return WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)


def compute_class_weights(y, device="cpu"):
    """Compute inverse-frequency class weights for NLLLoss."""
    classes, counts = np.unique(y, return_counts=True)
    weights = len(y) / (len(classes) * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


class EarlyStopping:
    """Patience-based early stopping. Saves best state_dict in memory."""

    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_state = None

    def step(self, val_loss, model):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            return False
        self.counter += 1
        return self.counter >= self.patience

    def load_best(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


def finetune_model(model, train_loader, val_loader, config, device, class_weights=None):
    """Core training loop: Adam, ReduceLROnPlateau, NLLLoss, early stopping.

    Returns (model, history_dict).
    CRITICAL: Uses NLLLoss because EEGNetv4 includes LogSoftmax.
    """
    model = model.to(device)
    model.train()

    lr = config.get("learning_rate", 1e-4)
    wd = config.get("weight_decay", 1e-4)
    max_epochs = config.get("max_epochs", 15)
    patience = config.get("early_stopping_patience", 5)
    min_delta = config.get("early_stopping_min_delta", 1e-4)
    sched_patience = config.get("scheduler_patience", 3)
    min_lr = config.get("min_lr", 1e-6)

    criterion = nn.NLLLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=sched_patience, factor=0.5, min_lr=min_lr
    )
    early_stop = EarlyStopping(patience=patience, min_delta=min_delta)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}

    for epoch in range(1, max_epochs + 1):
        # --- Train ---
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            out = model(X_batch)
            loss = criterion(out, y_batch)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(y_batch)
            correct += (out.argmax(1) == y_batch).sum().item()
            total += len(y_batch)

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
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        print(
            f"  Epoch {epoch:3d}/{max_epochs} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f} | "
            f"lr={current_lr:.2e}"
        )

        scheduler.step(val_loss)

        if early_stop.step(val_loss, model):
            print(f"  Early stopping at epoch {epoch}")
            break

    early_stop.load_best(model)
    model.eval()
    return model, history


def save_model_checkpoint(model, path, metadata=None):
    """Save state_dict + JSON metadata side-by-side."""
    torch.save(model.state_dict(), path)
    if metadata is not None:
        json_path = str(path).rsplit(".", 1)[0] + ".json"
        with open(json_path, "w") as f:
            json.dump(metadata, f, indent=2)
    print(f"  Checkpoint saved: {path}")


def load_finetuned_eegnet(checkpoint_path, n_chans, n_times, n_classes=2,
                          F1=8, D=2, F2=16, kernel_length=64, drop_prob=0.25):
    """Load a fine-tuned EEGNetv4 from a checkpoint file."""
    from eegnet_feature_extractor import EEGNetv4

    model = EEGNetv4(
        in_chans=n_chans, n_classes=n_classes, input_window_samples=n_times,
        F1=F1, D=D, F2=F2, kernel_length=kernel_length, drop_prob=drop_prob,
    )
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model
