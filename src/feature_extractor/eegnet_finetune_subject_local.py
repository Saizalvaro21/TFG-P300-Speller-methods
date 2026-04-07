"""Per-subject EEGNet fine-tuning + feature extraction (local, all studies).

Iterates all 18 studies sequentially. For each subject:
  1. Loads preprocessed epochs from cache
  2. Fine-tunes EEGNet (from global checkpoint or HuggingFace pretrained)
  3. Extracts 128-dim features

Output compatible with downstream pipeline (train_eval_models.py):
  Data/inputs/StudyK/eegnet_finetuned_features/
    general/{subject}_train_features.npz   # X: (N, 128), y: (N,)
    {task}/{subject}_{task}_train_features.npz
    model_info.json
"""

import os
import sys
import glob
import json
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from eegnet_feature_extractor import (
    EEGNetv4, BASE_CHS,
    load_pretrained_eegnet, create_feature_extractor, extract_features,
    edf_list_by_task, get_all_tasks,
)
from eegnet_finetune_utils import (
    EEGEpochDataset, make_weighted_sampler, compute_class_weights,
    finetune_model, load_finetuned_eegnet,
)

ALL_STUDIES = [
    "StudyK", "StudyA", "StudyB", "StudyC", "StudyD", "StudyE",
    "StudyF", "StudyG", "StudyH", "StudyI", "StudyJ", "StudyL",
    "StudyN", "StudyO", "StudyQ", "StudyR", "StudyS1", "StudyS2",
]


def load_base_model(base_model_path, model_config, n_chans, n_times):
    """Load the base model: either a local checkpoint or HuggingFace pretrained."""
    F1 = model_config.get("F1", 8)
    D = model_config.get("D", 2)
    F2 = model_config.get("F2", 16)
    kernel_length = model_config.get("kernel_length", 64)
    drop_prob = model_config.get("drop_prob", 0.25)

    if base_model_path:
        print(f"  Loading base model from checkpoint: {base_model_path}")
        return load_finetuned_eegnet(
            base_model_path, n_chans, n_times,
            F1=F1, D=D, F2=F2, kernel_length=kernel_length, drop_prob=drop_prob,
        )
    else:
        pretrained = model_config.get("pretrained_model", "EEGNetv4_Lee2019_MI")
        print(f"  Loading pretrained model: {pretrained}")
        model, _ = load_pretrained_eegnet(pretrained, n_chans, n_times)
        return model


def finetune_and_extract(X_train, y_train, X_test, y_test,
                         base_model_path, model_config, subject_config, device):
    """Fine-tune EEGNet on subject data, then extract features."""
    n_chans, n_times = X_train.shape[1], X_train.shape[2]
    model = load_base_model(base_model_path, model_config, n_chans, n_times)

    # Split training data for early stopping validation
    val_split = subject_config.get("val_split", 0.2)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=val_split, stratify=y_train, random_state=42,
    )
    print(f"    Train/Val split: {len(y_tr)}/{len(y_val)} (val={val_split:.0%})")

    # DataLoaders
    train_ds = EEGEpochDataset(X_tr, y_tr)
    val_ds = EEGEpochDataset(X_val, y_val)

    batch_size = subject_config.get("batch_size", 64)
    sampler = make_weighted_sampler(y_tr) if subject_config.get("use_weighted_sampler", True) else None
    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        sampler=sampler, shuffle=(sampler is None), drop_last=False,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Class weights
    class_weights = compute_class_weights(y_tr, device) if subject_config.get("use_class_weights", True) else None

    # Fine-tune
    model, history = finetune_model(model, train_loader, val_loader, subject_config, device, class_weights)

    # Extract features from fine-tuned model
    extractor = create_feature_extractor(model).to(device)
    F_train = extract_features(extractor, X_train, batch_size, device)
    F_test = extract_features(extractor, X_test, batch_size, device)

    return F_train, F_test, history


def load_cached_epochs(cache_dir, study, subject, session, phase, task=None):
    """Load preprocessed epochs from cache. Returns (X, y) or (None, None)."""
    if task:
        npz_path = Path(cache_dir) / study / f"{subject}_{session}_{phase}_{task}.npz"
    else:
        npz_path = Path(cache_dir) / study / f"{subject}_{session}_{phase}.npz"

    if not npz_path.exists():
        return None, None

    data = np.load(npz_path)
    X, y = data["X"], data["y"]
    data.close()
    return X, y


def process_subject_session(study, subject, session, sub_out,
                            cache_dir, base_model_path, model_config, subject_config,
                            device, mode="general", task_name=None):
    """Process one subject session: load cache -> fine-tune -> extract features."""
    if mode == "general":
        prefix = subject
    else:
        prefix = f"{subject}_{task_name}"

    # Skip if output files already exist
    train_path = sub_out / f"{prefix}_train_features.npz"
    test_path = sub_out / f"{prefix}_test_features.npz"
    if train_path.exists() and test_path.exists():
        print(f"  SKIP {prefix} (features already exist)")
        return "skipped"

    # Load from cache
    X_train, y_train = load_cached_epochs(cache_dir, study, subject, session, "train", task_name)
    X_test, y_test = load_cached_epochs(cache_dir, study, subject, session, "test", task_name)

    if X_train is None or X_test is None:
        print(f"  SKIP {prefix} (no cached data)")
        return None

    # Check minimum samples for stratified split
    min_class = min(np.bincount(y_train))
    if min_class < 2:
        print(f"  SKIP {prefix}: not enough samples in minority class ({min_class})")
        return None

    print(f"  Processing {prefix} ({len(y_train)} train, {len(y_test)} test, pos={y_train.mean():.4f})")

    Ftr, Fte, history = finetune_and_extract(
        X_train, y_train, X_test, y_test,
        base_model_path, model_config, subject_config, device,
    )

    sub_out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(train_path, X=Ftr, y=y_train)
    np.savez_compressed(test_path, X=Fte, y=y_test)

    meta = {
        "subject": subject,
        "task": task_name if mode == "task" else "all",
        "base_channels": BASE_CHS,
        "n_train_epochs": len(y_train),
        "n_test_epochs": len(y_test),
        "feature_dim": Ftr.shape[1],
        "base_model": base_model_path or model_config.get("pretrained_model"),
        "best_val_loss": min(history["val_loss"]),
        "best_val_acc": max(history["val_acc"]),
        "epochs_trained": len(history["train_loss"]),
    }
    (sub_out / f"{prefix}_features_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"    Train: {Ftr.shape}, Test: {Fte.shape}")
    return {"train_shape": Ftr.shape, "test_shape": Fte.shape}


def process_study(study, data_base, cache_dir, output_base,
                  base_model_path, model_config, subject_config, device):
    """Process all subjects in one study."""
    study_path = data_base / study
    study_name = study_path.name.replace("Study", "")
    subject_dirs = sorted(glob.glob(str(study_path / f"{study_name}_*")))

    if not subject_dirs:
        print(f"  No subjects found in {study_path}")
        return {"processed": 0, "skipped": 0, "failed": 0}

    out_base = output_base / study / "eegnet_finetuned_features"

    totals = {"processed": 0, "skipped": 0, "failed": 0}

    for subj_path in subject_dirs:
        subject = os.path.basename(subj_path)
        sessions = sorted(glob.glob(os.path.join(subj_path, "SE*")))

        for session_dir in sessions:
            session = os.path.basename(session_dir)
            print(f"\n  {subject}/{session}")

            # General (all tasks combined)
            print(f"  [GENERAL]")
            result = process_subject_session(
                study, subject, session, out_base / "general",
                cache_dir, base_model_path, model_config, subject_config,
                device, mode="general",
            )
            if result == "skipped":
                totals["skipped"] += 1
            elif result is None:
                totals["failed"] += 1
            else:
                totals["processed"] += 1

            # Per-task: discover tasks from data directory
            tr_tasks = edf_list_by_task(session_dir, "Train")
            te_tasks = edf_list_by_task(session_dir, "Test")
            common_tasks = sorted(set(tr_tasks.keys()) & set(te_tasks.keys()))

            for task_name in common_tasks:
                print(f"  [TASK: {task_name}]")
                result = process_subject_session(
                    study, subject, session, out_base / task_name,
                    cache_dir, base_model_path, model_config, subject_config,
                    device, mode="task", task_name=task_name,
                )
                if result == "skipped":
                    totals["skipped"] += 1
                elif result is None:
                    totals["failed"] += 1
                else:
                    totals["processed"] += 1

    # Write model_info.json for this study
    out_base.mkdir(parents=True, exist_ok=True)
    (out_base / "model_info.json").write_text(json.dumps({
        "type": "eegnet_finetuned_subject",
        "base_model": base_model_path or model_config.get("pretrained_model"),
        "feature_dim": 128,
        "subject_config": subject_config,
    }, indent=2))

    return totals


def main():
    ap = argparse.ArgumentParser(
        description="Per-subject EEGNet fine-tuning + feature extraction (local, all studies)")
    ap.add_argument("--data-base-path", required=True,
                     help="Base path containing Study* directories")
    ap.add_argument("--cache-dir", required=True,
                     help="Directory with cached preprocessed .npz files")
    ap.add_argument("--output-base", required=True,
                     help="Base output directory (e.g., Data/inputs)")
    ap.add_argument("--config", type=str, default=None,
                     help="Path to JSON config (reads 'subject' and 'model' sections)")
    ap.add_argument("--base-model", type=str, default=None,
                     help="Path to global fine-tuned checkpoint (default: use HuggingFace pretrained)")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--studies", nargs="*", default=None,
                     help="Subset of studies to process (default: all 18)")
    args = ap.parse_args()

    # Load config
    subject_config = {}
    model_config = {}
    if args.config:
        with open(args.config) as f:
            full_config = json.load(f)
        subject_config = full_config.get("subject", full_config)
        model_config = full_config.get("model", {})

    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    print(f"Device: {device}")

    studies = args.studies or ALL_STUDIES
    data_base = Path(args.data_base_path)
    cache_dir = Path(args.cache_dir)
    output_base = Path(args.output_base)

    print(f"Subject fine-tuning (local)")
    print(f"  Data base:   {data_base}")
    print(f"  Cache dir:   {cache_dir}")
    print(f"  Output base: {output_base}")
    print(f"  Base model:  {args.base_model or 'HuggingFace pretrained'}")
    print(f"  Studies:     {studies}")

    grand_totals = {"processed": 0, "skipped": 0, "failed": 0}
    t0 = time.time()

    for study in studies:
        study_path = data_base / study
        if not study_path.exists():
            print(f"\n  Warning: {study_path} not found, skipping")
            continue

        print(f"\n{'='*60}\n{study}\n{'='*60}")
        t_study = time.time()
        r = process_study(
            study, data_base, cache_dir, output_base,
            args.base_model, model_config, subject_config, device,
        )
        elapsed_study = time.time() - t_study
        for k in grand_totals:
            grand_totals[k] += r[k]
        print(f"\n  {study} done: {r} ({elapsed_study:.0f}s)")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Subject fine-tuning complete! ({elapsed:.0f}s)")
    print(f"  Processed: {grand_totals['processed']}")
    print(f"  Skipped:   {grand_totals['skipped']}")
    print(f"  Failed:    {grand_totals['failed']}")
    print(f"{'='*60}")

    sys.exit(grand_totals["failed"])


if __name__ == "__main__":
    main()
