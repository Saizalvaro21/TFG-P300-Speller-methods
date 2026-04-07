# xdawn_features.py

import os
import glob
import json
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
import mne
from mne.preprocessing import Xdawn

#Find all EDF files a session dir
def edf_list(session_dir, phase):
    return sorted(glob.glob(os.path.join(session_dir, phase, "**", "*.edf"), recursive=True))

#Find all EDF files in a task folder
def edf_list_by_task(session_dir, phase):
    all_files = sorted(glob.glob(os.path.join(session_dir, phase, "**", "*.edf"), recursive=True))
    tasks = defaultdict(list)
    for f in all_files:
        # Task is the parent folder of the EDF file
        task_name = Path(f).parent.name
        tasks[task_name].append(f)
    return dict(tasks)

# Process EDF files and extract epochs from EUREKA-2025-repo -- xdawn-feature_extractor
def build_epochs(edf_files, resample=256.0, tmin=-0.2, tmax=0.8, baseline=(-0.2, 0.0),
                 notch=(50,), bp=(0.1, 15.0), decim=1, max_epochs=None, max_files=None):
    Xs, ys, info_ref = [], [], None
    n_total = 0
    for i, f in enumerate(edf_files):
        if max_files is not None and i >= max_files:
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
            labels = (st[onsets] > 0).astype(np.int32)
            events = np.column_stack([onsets.astype(np.int32),
                                      np.zeros_like(onsets, dtype=np.int32),
                                      labels]).astype(np.int32)
            event_id = {"non": 0, "target": 1}
        else:
            events, ann = mne.events_from_annotations(raw, verbose=False)
            lower = {k.lower(): v for k, v in ann.items()}
            code_t = lower.get("target")
            code_n = lower.get("non") or lower.get("nontarget")
            if code_t is None or code_n is None:
                continue
            keep = np.isin(events[:, 2], [code_n, code_t])
            events = events[keep].copy()
            events[:, 2] = np.where(events[:, 2] == code_t, 1, 0)
            events = events.astype(np.int32)
            event_id = {"non": 0, "target": 1}

        raw.pick_types(eeg=True, eog=False, stim=False, misc=False)
        raw.set_montage("standard_1020", match_case=False, on_missing="ignore")
        if notch:
            raw.notch_filter(freqs=list(notch), picks="eeg")
        raw.filter(bp[0], bp[1], method="iir", picks="eeg")

        ep = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                        baseline=baseline, preload=True, picks="eeg", decim=decim, verbose=False)
        if len(ep) == 0:
            continue

        if max_epochs is not None and n_total + len(ep) > max_epochs:
            take = max_epochs - n_total
            if take <= 0:
                break
            ep = ep[:take]
        n_total += len(ep)

        if info_ref is None:
            info_ref = ep.info
        Xs.append(ep.get_data())
        ys.append(ep.events[:, 2].astype(np.int32))

        if max_epochs is not None and n_total >= max_epochs:
            break

    if not Xs:
        raise RuntimeError("No epochs built.")
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0).astype(np.int32)
    return X, y, info_ref, ep.tmin, float(info_ref['sfreq'])

# Apply Xdawn to get embedding
def feats_from_epo(E, n_comp, tmin_epo, sfreq, t0=0.0, t1=0.6, win=0.15, step=0.15):
    start = int((t0 - tmin_epo) * sfreq)
    end = int((t1 - tmin_epo) * sfreq)
    w = int(win * sfreq)
    s = int(step * sfreq)
    starts = list(range(start, max(start, end - w) + 1, s))
    F = []
    for e in E:  
        vec = []
        for a in starts:
            b = a + w
            if b > e.shape[1]:
                vec.extend([0.0] * n_comp)
            else:
                vec.extend(e[:, a:b].mean(axis=1))
        F.append(vec)
    return np.asarray(F, dtype=np.float32)

#  Process a subject session and extract xdawn features
def process_subject_session(session_dir, sub_out, args, mode="general", task_name=None):
    subject = Path(session_dir).parent.name  
    
    if mode == "general":
        tr_list = edf_list(session_dir, "Train")
        te_list = edf_list(session_dir, "Test")
        output_prefix = subject
    else:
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
        Xtr_raw, ytr, info, tmin_epo, sf = build_epochs(
            tr_list, decim=args.decim,
            max_epochs=args.max_epochs_train, max_files=args.max_files_train
        )
        Xte_raw, yte, _, _, _ = build_epochs(
            te_list, decim=args.decim,
            max_epochs=args.max_epochs_test, max_files=args.max_files_test
        )
    except RuntimeError as e:
        print(f"  Error building epochs for {output_prefix}: {e}")
        return None

    ytr = ytr.astype(np.int32)
    yte = yte.astype(np.int32)

    events_tr = np.column_stack([
        np.arange(len(ytr), dtype=np.int32),
        np.zeros(len(ytr), dtype=np.int32),
        ytr
    ]).astype(np.int32)
    event_id = {"non": 0, "target": 1}

    events_te = np.column_stack([
        np.arange(len(yte), dtype=np.int32),
        np.zeros(len(yte), dtype=np.int32),
        yte
    ]).astype(np.int32)

    ep_tr = mne.EpochsArray(Xtr_raw, info=info, events=events_tr, event_id=event_id, 
                            tmin=tmin_epo, verbose=False)
    ep_te = mne.EpochsArray(Xte_raw, info=info, events=events_te, event_id=event_id, 
                            tmin=tmin_epo, verbose=False)

    # Apply xDAWN
    xd = Xdawn(n_components=args.ncomp, reg=0.1)
    xd.fit(ep_tr)
    Etr = xd.transform(ep_tr)
    Ete = xd.transform(ep_te)

    Ftr = feats_from_epo(Etr, args.ncomp, tmin_epo, sf, args.t0, args.t1, args.win, args.step)
    Fte = feats_from_epo(Ete, args.ncomp, tmin_epo, sf, args.t0, args.t1, args.win, args.step)

    # Save outputs
    sub_out.mkdir(parents=True, exist_ok=True)
    
    np.savez_compressed(sub_out / f"{output_prefix}_train_features.npz", X=Ftr, y=ytr)
    np.savez_compressed(sub_out / f"{output_prefix}_test_features.npz", X=Fte, y=yte)

    meta = {
        "subject": subject,
        "task": task_name if mode == "task" else "all",
        "mode": mode,
        "sfreq": sf,
        "tmin": tmin_epo,
        "ncomp": args.ncomp,
        "t0": args.t0,
        "t1": args.t1,
        "win": args.win,
        "step": args.step,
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
    ap = argparse.ArgumentParser(description="Extract xDAWN features from EEG data")
    ap.add_argument("--study-path", required=True, 
                    help="Path to study directory (e.g., data/StudyA)")
    ap.add_argument("--outdir", required=True,
                    help="Output directory for features (e.g., inputs/studyA)")
    ap.add_argument("--ncomp", type=int, default=3,
                    help="Number of xDAWN components")
    ap.add_argument("--t0", type=float, default=0.0,
                    help="Start time for feature extraction (seconds)")
    ap.add_argument("--t1", type=float, default=0.6,
                    help="End time for feature extraction (seconds)")
    ap.add_argument("--win", type=float, default=0.15,
                    help="Window size for feature extraction (seconds)")
    ap.add_argument("--step", type=float, default=0.15,
                    help="Step size for feature extraction (seconds)")
    ap.add_argument("--decim", type=int, default=2,
                    help="Decimation factor")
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