# 64_features.py

import os
import glob
import json
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import mne

BASE_CHS = ["F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "PO7", "PO8", "Oz", "Fp1", "Fp2", "O1", "O2"]


#Find all EDF files a session dir
def edf_list(session_dir, phase):
    return sorted(glob.glob(os.path.join(session_dir, phase, "**", "*.edf"), recursive=True))

#Find all EDF files in a task folder
def edf_list_by_task(session_dir, phase):
    all_files = sorted(glob.glob(os.path.join(session_dir, phase, "**", "*.edf"), recursive=True))
    tasks = defaultdict(list)
    for f in all_files:
        task_name = Path(f).parent.name
        tasks[task_name].append(f)
    return dict(tasks)


# Process EDF files and extract epochs from EUREKA-2025-repo
def epochs_from_files(edf_files, resample=256.0, tmin=-0.2, tmax=0.8, baseline=(-0.2, 0.0),
                      notch=(50,), bp=(0.1, 15.0), decim=1, max_epochs=None, max_files=None):
    Xs, ys, info_ref = [], [], None
    n_ep_total = 0

    for fi, f in enumerate(edf_files):
        if max_files is not None and fi >= max_files:
            break

        raw = mne.io.read_raw_edf(f, preload=True, verbose=False)

        if abs(raw.info["sfreq"] - resample) > 1e-6:
            raw.resample(resample)

        raw.rename_channels(lambda s: s.replace("EEG_", "") if s.startswith("EEG_") else s)

        if "P08" in raw.ch_names and "PO8" not in raw.ch_names:
            mne.rename_channels(raw.info, {"P08": "PO8"})

        if {"StimulusBegin", "StimulusType"}.issubset(set(raw.ch_names)):
            sb = raw.copy().pick(["StimulusBegin"]).get_data().ravel()
            st = raw.copy().pick(["StimulusType"]).get_data().ravel()
            onsets = np.where((sb[:-1] < 0.5) & (sb[1:] >= 0.5))[0] + 1
            if onsets.size == 0:
                continue
            labels = (st[onsets] > 0).astype(int)
            events = np.column_stack([onsets, np.zeros_like(onsets), labels]).astype(int)
            event_id = {"non": 0, "target": 1}
        else:
            events, ann = mne.events_from_annotations(raw, verbose=False)
            lower = {k.lower(): v for k, v in ann.items()}
            code_t = lower.get("target")
            code_n = lower.get("non") or lower.get("nontarget")
            if code_t is None or code_n is None:
                continue
            keep = np.isin(events[:, 2], [code_n, code_t])
            events = events[keep]
            events[:, 2] = np.where(events[:, 2] == code_t, 1, 0)
            event_id = {"non": 0, "target": 1}

        raw.pick_types(eeg=True, eog=False, stim=False, misc=False)
        raw.set_montage("standard_1020", match_case=False, on_missing="ignore")

        if notch:
            raw.notch_filter(freqs=list(notch), picks="eeg")
        raw.filter(bp[0], bp[1], method="iir", picks="eeg")

        ep = mne.Epochs(
            raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
            baseline=baseline, preload=True, picks="eeg",
            decim=decim, verbose=False
        )

        if len(ep) == 0:
            continue

        if max_epochs is not None and n_ep_total + len(ep) > max_epochs:
            take = max_epochs - n_ep_total
            if take <= 0:
                break
            ep = ep[:take]

        n_ep_total += len(ep)

        if info_ref is None:
            info_ref = ep.info

        Xs.append(ep.get_data())
        ys.append(ep.events[:, 2])

        if max_epochs is not None and n_ep_total >= max_epochs:
            break

    if not Xs:
        raise RuntimeError("No epochs were created.")

    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0).astype(np.int32)
    return X, y, info_ref

# Extract 64 features from epochs (16 channels x 4 time windows) - EUREKA-2025-baseline repo
def extract_64(X, info, tmin=-0.2, sfreq=256.0):
    start_idx = int((0.0 - tmin) * sfreq)
    w = int(0.15 * sfreq)
    idx_windows = [(start_idx + i * w, start_idx + (i + 1) * w) for i in range(4)]
    ch_to_idx = {ch: i for i, ch in enumerate(info.ch_names)}

    feats = []
    for e in X:
        vec = []
        for ch in BASE_CHS:
            ci = ch_to_idx.get(ch)
            for a, b in idx_windows:
                if ci is None or b > e.shape[1]:
                    vec.append(0.0)
                else:
                    vec.append(float(e[ci, a:b].mean()))
        feats.append(vec)

    F = np.asarray(feats, dtype=np.float32)
    assert F.shape[1] == 64, f"Expected 64 features, got {F.shape[1]}"
    return F

# Process a subject session and extract 64 features.
def process_subject_session(session_dir, sub_out, args, mode="general", task_name=None):
    subject = Path(session_dir).parent.name  # e.g., A_01
    
    if mode == "general":
        tr_list = edf_list(session_dir, "Train")
        te_list = edf_list(session_dir, "Test")
        output_prefix = subject
    else:
        # Get files for specific task
        tr_tasks = edf_list_by_task(session_dir, "Train")
        te_tasks = edf_list_by_task(session_dir, "Test")
        tr_list = tr_tasks.get(task_name, [])
        te_list = te_tasks.get(task_name, [])
        output_prefix = f"{subject}_{task_name}"
    
    if not tr_list or not te_list:
        print(f"  No Train/Test EDF files found for {output_prefix}")
        return None
    
    # Skip if output files already exist
    train_path = sub_out / f"{output_prefix}_train_features.npz"
    test_path = sub_out / f"{output_prefix}_test_features.npz"
    if train_path.exists() and test_path.exists():
        print(f"  SKIP {output_prefix} (features already exist)")
        return "skipped"
    
    print(f"  Processing {output_prefix} ({len(tr_list)} train files, {len(te_list)} test files)")
    
    try:
        Xtr_e, ytr, info = epochs_from_files(
            tr_list,
            decim=args.decim,
            max_epochs=args.max_epochs_train,
            max_files=args.max_files_train,
        )

        Xte_e, yte, _ = epochs_from_files(
            te_list,
            decim=args.decim,
            max_epochs=args.max_epochs_test,
            max_files=args.max_files_test,
        )
    except RuntimeError as e:
        print(f"  Error building epochs for {output_prefix}: {e}")
        return None

    Ftr = extract_64(Xtr_e, info, tmin=-0.2, sfreq=float(info["sfreq"]))
    Fte = extract_64(Xte_e, info, tmin=-0.2, sfreq=float(info["sfreq"]))

    sub_out.mkdir(parents=True, exist_ok=True)
    
    np.savez_compressed(sub_out / f"{output_prefix}_train_features.npz", X=Ftr, y=ytr)
    np.savez_compressed(sub_out / f"{output_prefix}_test_features.npz", X=Fte, y=yte)

    meta = {
        "subject": subject,
        "task": task_name if mode == "task" else "all",
        "mode": mode,
        "sfreq": float(info["sfreq"]),
        "ch_names": info.ch_names,
        "base_channels": BASE_CHS,
        "decim": args.decim,
        "n_train_epochs": len(ytr),
        "n_test_epochs": len(yte),
    }

    (sub_out / f"{output_prefix}_features_meta.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8"
    )

    print(f"    Train: {Ftr.shape}, Test: {Fte.shape}, Pos-rate: {ytr.mean():.4f}/{yte.mean():.4f}")
    
    return {"train_shape": Ftr.shape, "test_shape": Fte.shape}

# Get all task names
def get_all_tasks(study_path):
    tasks = set()
    for session_dir in glob.glob(os.path.join(study_path, "*", "SE*")):
        for phase in ["Train", "Test"]:
            task_dirs = glob.glob(os.path.join(session_dir, phase, "*"))
            for task_dir in task_dirs:
                if os.path.isdir(task_dir):
                    tasks.add(os.path.basename(task_dir))
    return sorted(tasks)


def main():
    ap = argparse.ArgumentParser(description="Extract 64 features from EEG data")
    ap.add_argument("--study-path", required=True, 
                    help="Path to study directory (e.g., data/StudyA)")
    ap.add_argument("--outdir", required=True,
                    help="Output directory for features (e.g., inputs/studyA)")
    ap.add_argument("--decim", type=int, default=1,
                    help="Decimation factor (1=no decimation; 2≈128Hz, 4≈64Hz)")
    ap.add_argument("--max-files-train", type=int, default=None,
                    help="Maximum number of training files to process per subject")
    ap.add_argument("--max-files-test", type=int, default=None,
                    help="Maximum number of test files to process per subject")
    ap.add_argument("--max-epochs-train", type=int, default=None,
                    help="Maximum number of training epochs per subject")
    ap.add_argument("--max-epochs-test", type=int, default=None,
                    help="Maximum number of test epochs per subject")
    args = ap.parse_args()

    study_path = Path(args.study_path)
    out_base = Path(args.outdir)
    
    if not study_path.exists():
        raise ValueError(f"Study path does not exist: {study_path}")
    
    study_name = study_path.name.replace("Study", "")
    subject_dirs = sorted(glob.glob(str(study_path / f"{study_name}_*")))
    
    if not subject_dirs:
        raise ValueError(f"No subject directories found in {study_path}")
    
    print(f"Found {len(subject_dirs)} subjects in {study_path}")
    
    all_tasks = get_all_tasks(str(study_path))
    print(f"Found tasks: {all_tasks}")

    n_processed = 0
    n_skipped = 0
    n_failed = 0
    
    # Process each subject
    for subject_path in subject_dirs:
        subject = os.path.basename(subject_path)
        print(f"\n{'='*60}")
        print(f"Processing subject: {subject}")
        print(f"{'='*60}")
        
        session_dirs = sorted(glob.glob(os.path.join(subject_path, "SE*")))
        
        for session_dir in session_dirs:
            session_name = os.path.basename(session_dir)
            print(f"\n  Session: {session_name}")
            
            print(f"\n  [GENERAL - All tasks combined]")
            general_out = out_base / "general"
            result = process_subject_session(session_dir, general_out, args, mode="general")
            if result == "skipped":
                n_skipped += 1
            elif result is None:
                n_failed += 1
            else:
                n_processed += 1
            
            tr_tasks = edf_list_by_task(session_dir, "Train")
            te_tasks = edf_list_by_task(session_dir, "Test")
            
            common_tasks = set(tr_tasks.keys()) & set(te_tasks.keys())
            
            for task_name in sorted(common_tasks):
                print(f"\n  [TASK: {task_name}]")
                task_out = out_base / task_name
                result = process_subject_session(session_dir, task_out, args, 
                                       mode="task", task_name=task_name)
                if result == "skipped":
                    n_skipped += 1
                elif result is None:
                    n_failed += 1
                else:
                    n_processed += 1
    
    print(f"\n{'='*60}")
    print(f"Feature extraction complete!")
    print(f"  Processed: {n_processed}")
    print(f"  Skipped (already existed): {n_skipped}")
    print(f"  Failed: {n_failed}")
    print(f"Output directory: {out_base}")
    print(f"{'='*60}")

    import sys
    sys.exit(n_failed)


if __name__ == "__main__":
    main()