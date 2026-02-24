"""Preprocess all EDFs and cache epochs as .npz files.

Reuses epochs_from_files() and select_channels() from eegnet_feature_extractor.py.
Saves Train and Test separately per subject/session, plus per-task splits.
Resumible: skips .npz files that already exist.

Output structure:
  Data/cache/preprocessed_epochs/
    StudyK/
      K_01_SE001_train.npz          # X: (N, 16, 257), y: (N,)
      K_01_SE001_test.npz
      K_01_SE001_train_CB.npz       # Per task
      K_01_SE001_test_CB.npz
      ...
"""

import os
import sys
import glob
import json
import time
import argparse
from pathlib import Path

import numpy as np

from eegnet_feature_extractor import (
    epochs_from_files, select_channels, edf_list, edf_list_by_task, BASE_CHS,
)

ALL_STUDIES = [
    "StudyK", "StudyA", "StudyB", "StudyC", "StudyD", "StudyE",
    "StudyF", "StudyG", "StudyH", "StudyI", "StudyJ", "StudyL",
    "StudyN", "StudyO", "StudyQ", "StudyR", "StudyS1", "StudyS2",
]


def cache_epochs_from_files(edf_files, out_path, decim=1):
    """Run epochs_from_files, select channels, and save as .npz. Returns shape or None."""
    if out_path.exists():
        return "skipped"
    if not edf_files:
        return None
    try:
        X, y, info = epochs_from_files(edf_files, decim=decim)
        X = select_channels(X, info)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, X=X, y=y)
        return X.shape
    except RuntimeError as e:
        print(f"    Error: {e}")
        return None


def process_session(session_dir, study_cache, subject, session, decim):
    """Cache train/test epochs for one session, both general and per-task."""
    prefix = f"{subject}_{session}"
    results = {"cached": 0, "skipped": 0, "failed": 0}

    for phase in ["train", "test"]:
        phase_cap = phase.capitalize()  # "Train" / "Test"
        out_path = study_cache / f"{prefix}_{phase}.npz"
        files = edf_list(session_dir, phase_cap)

        result = cache_epochs_from_files(files, out_path, decim)
        if result == "skipped":
            print(f"    SKIP {prefix}_{phase} (exists)")
            results["skipped"] += 1
        elif result is None:
            print(f"    FAIL {prefix}_{phase} (no data)")
            results["failed"] += 1
        else:
            print(f"    OK   {prefix}_{phase}: {result}, pos={_pos_rate(out_path):.4f}")
            results["cached"] += 1

    # Per-task
    for phase in ["train", "test"]:
        phase_cap = phase.capitalize()
        task_files = edf_list_by_task(session_dir, phase_cap)
        for task_name, files in sorted(task_files.items()):
            out_path = study_cache / f"{prefix}_{phase}_{task_name}.npz"
            result = cache_epochs_from_files(files, out_path, decim)
            if result == "skipped":
                print(f"    SKIP {prefix}_{phase}_{task_name} (exists)")
                results["skipped"] += 1
            elif result is None:
                results["failed"] += 1
            else:
                print(f"    OK   {prefix}_{phase}_{task_name}: {result}")
                results["cached"] += 1

    return results


def _pos_rate(npz_path):
    """Quick positive rate from a saved .npz."""
    data = np.load(npz_path)
    rate = data["y"].mean()
    data.close()
    return rate


def process_study(study_path, cache_dir, decim):
    """Process all subjects/sessions in one study."""
    study_name = study_path.name.replace("Study", "")
    subject_dirs = sorted(glob.glob(str(study_path / f"{study_name}_*")))

    if not subject_dirs:
        print(f"  No subjects found in {study_path}")
        return {"cached": 0, "skipped": 0, "failed": 0}

    study_cache = Path(cache_dir) / study_path.name
    study_cache.mkdir(parents=True, exist_ok=True)

    totals = {"cached": 0, "skipped": 0, "failed": 0}

    for subj_path in subject_dirs:
        subject = os.path.basename(subj_path)
        sessions = sorted(glob.glob(os.path.join(subj_path, "SE*")))

        for session_dir in sessions:
            session = os.path.basename(session_dir)
            print(f"  {subject}/{session}")
            r = process_session(session_dir, study_cache, subject, session, decim)
            for k in totals:
                totals[k] += r[k]

    return totals


def main():
    ap = argparse.ArgumentParser(description="Preprocess EEG epochs and cache as .npz")
    ap.add_argument("--data-base-path", required=True,
                     help="Base path containing Study* directories")
    ap.add_argument("--cache-dir", required=True,
                     help="Output directory for cached .npz files")
    ap.add_argument("--studies", nargs="*", default=None,
                     help="Subset of studies to process (default: all 18)")
    ap.add_argument("--decim", type=int, default=1,
                     help="Decimation factor for epoch extraction")
    args = ap.parse_args()

    studies = args.studies or ALL_STUDIES
    data_base = Path(args.data_base_path)
    cache_dir = Path(args.cache_dir)

    print(f"Preprocessing epochs")
    print(f"  Data base: {data_base}")
    print(f"  Cache dir: {cache_dir}")
    print(f"  Studies:   {studies}")
    print(f"  Decim:     {args.decim}")

    grand_totals = {"cached": 0, "skipped": 0, "failed": 0}
    t0 = time.time()

    for study in studies:
        study_path = data_base / study
        if not study_path.exists():
            print(f"\n  Warning: {study_path} not found, skipping")
            continue

        print(f"\n{'='*60}\n{study}\n{'='*60}")
        r = process_study(study_path, cache_dir, args.decim)
        for k in grand_totals:
            grand_totals[k] += r[k]
        print(f"  Study totals: {r}")

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"Preprocessing complete! ({elapsed:.0f}s)")
    print(f"  Cached:  {grand_totals['cached']}")
    print(f"  Skipped: {grand_totals['skipped']}")
    print(f"  Failed:  {grand_totals['failed']}")
    print(f"  Output:  {cache_dir}")
    print(f"{'='*60}")

    # Write a summary JSON for downstream scripts to verify
    summary = {
        "studies": studies,
        "decim": args.decim,
        "base_channels": BASE_CHS,
        **grand_totals,
    }
    summary_path = cache_dir / "preprocess_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2))

    if grand_totals["cached"] == 0 and grand_totals["skipped"] == 0:
        sys.exit(1)  # nothing was produced at all


if __name__ == "__main__":
    main()
