import os
import glob
import json
import pickle
import argparse
from pathlib import Path
from collections import defaultdict, OrderedDict
import numpy as np
import mne

import torch
import torch.nn as nn
from torch.nn.functional import elu
from huggingface_hub import hf_hub_download

BASE_CHS = ["F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "PO7", "PO8", "Oz", "Fp1", "Fp2", "O1", "O2"]

PRETRAINED_MODELS = [
    "EEGNetv4_Lee2019_MI", "EEGNetv4_BNCI2014_001", "EEGNetv4_BNCI2014_002",
    "EEGNetv4_BNCI2014_004", "EEGNetv4_BNCI2015_001", "EEGNetv4_Cho2017",
    "EEGNetv4_GrosseWentrup2009", "EEGNetv4_MunichMI", "EEGNetv4_PhysionetMI",
    "EEGNetv4_Schirrmeister2017", "EEGNetv4_Shin2017A", "EEGNetv4_Weibo2014",
]


# EEGNet PyTorch (braindecode compatible)
class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, max_norm=1, **kwargs):
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class Expression(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


class EEGNetv4(nn.Sequential):
    def __init__(self, in_chans, n_classes, input_window_samples, F1=8, D=2, F2=16,
                 kernel_length=64, drop_prob=0.25, pool_mode="mean"):
        super().__init__()
        self.in_chans = in_chans
        self.F1, self.D, self.F2 = F1, D, F2
        self.kernel_length = kernel_length

        pool_class = nn.AvgPool2d if pool_mode == "mean" else nn.MaxPool2d

        self.add_module("reshape", Expression(lambda x: x.unsqueeze(1) if x.dim() == 3 else x.permute(0, 3, 1, 2)))
        self.add_module("conv_temporal", nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False))
        self.add_module("bnorm_temporal", nn.BatchNorm2d(F1, momentum=0.01, eps=1e-3))
        self.add_module("conv_spatial", Conv2dWithConstraint(F1, F1 * D, (in_chans, 1), groups=F1, bias=False, max_norm=1))
        self.add_module("bnorm_spatial", nn.BatchNorm2d(F1 * D, momentum=0.01, eps=1e-3))
        self.add_module("elu_1", Expression(elu))
        self.add_module("pool_1", pool_class(kernel_size=(1, 4), stride=(1, 4)))
        self.add_module("drop_1", nn.Dropout(drop_prob))
        self.add_module("conv_sep_depth", nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False))
        self.add_module("conv_sep_point", nn.Conv2d(F1 * D, F2, (1, 1), bias=False))
        self.add_module("bnorm_sep", nn.BatchNorm2d(F2, momentum=0.01, eps=1e-3))
        self.add_module("elu_2", Expression(elu))
        self.add_module("pool_2", pool_class(kernel_size=(1, 8), stride=(1, 8)))
        self.add_module("drop_2", nn.Dropout(drop_prob))

        final_length = input_window_samples // 32
        self.add_module("conv_classifier", nn.Conv2d(F2, n_classes, (1, final_length), bias=True))
        self.add_module("softmax", nn.LogSoftmax(dim=1))
        self.add_module("squeeze", Expression(lambda x: x.squeeze(3).squeeze(2)))
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


def create_feature_extractor(model):
    layers = []
    for name, layer in model.named_children():
        if 'classifier' in name or 'softmax' in name or 'squeeze' in name:
            break
        layers.append((name, layer))
    extractor = nn.Sequential(OrderedDict(layers))
    extractor.add_module("flatten", nn.Flatten())
    extractor.eval()
    for p in extractor.parameters():
        p.requires_grad = False
    return extractor


def load_pretrained_eegnet(model_name, n_chans, n_times, n_classes=2):
    try:
        path_kwargs = hf_hub_download(repo_id='PierreGtch/EEGNetv4', filename=f'{model_name}/kwargs.pkl')
        path_params = hf_hub_download(repo_id='PierreGtch/EEGNetv4', filename=f'{model_name}/torch_params.pkl')

        with open(path_kwargs, 'rb') as f:
            kwargs = pickle.load(f)
        cfg = kwargs.get('module_kwargs', {})
        print(f"  Pre-trained config: {cfg}")

        pretrained_state = torch.load(path_params, map_location='cpu', weights_only=False)
        model = EEGNetv4(in_chans=n_chans, n_classes=n_classes, input_window_samples=n_times,
                         F1=cfg.get('F1', 8), D=cfg.get('D', 2), F2=cfg.get('F2', 16),
                         kernel_length=cfg.get('kernel_length', 64), drop_prob=cfg.get('drop_prob', 0.25))

        model_state = model.state_dict()
        loaded = 0
        for key, val in pretrained_state.items():
            if key in model_state and model_state[key].shape == val.shape:
                model_state[key] = val
                loaded += 1
        model.load_state_dict(model_state)
        print(f"  Loaded {loaded} layers from pre-trained model")
        return model, cfg

    except Exception as e:
        print(f"  Warning: Could not load pre-trained weights: {e}")
        return EEGNetv4(in_chans=n_chans, n_classes=n_classes, input_window_samples=n_times), {}


def load_finetuned_eegnet(model_dir, n_classes=2):
    """Load a locally finetuned EEGNet model from a directory containing .pt and .json files."""
    model_dir = Path(model_dir)
    pt_file = model_dir / "eegnet_global_local.pt"
    json_file = model_dir / "eegnet_global_local.json"

    if not pt_file.exists():
        raise FileNotFoundError(f"Model file not found: {pt_file}")

    # Load config
    cfg = {}
    if json_file.exists():
        with open(json_file) as f:
            cfg = json.load(f)
    print(f"  Finetuned model config: n_chans={cfg.get('n_chans', 16)}, "
          f"n_times={cfg.get('n_times', 257)}, feature_dim={cfg.get('feature_dim', 128)}")

    n_chans = cfg.get("n_chans", 16)
    n_times = cfg.get("n_times", 257)

    model = EEGNetv4(in_chans=n_chans, n_classes=n_classes, input_window_samples=n_times,
                     F1=8, D=2, F2=16, kernel_length=64, drop_prob=0.25)

    state_dict = torch.load(pt_file, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)
    print(f"  Loaded finetuned model from {pt_file}")
    return model, cfg


# Data loading (from 64_features.py)
def edf_list(session_dir, phase):
    return sorted(glob.glob(os.path.join(session_dir, phase, "**", "*.edf"), recursive=True))


def edf_list_by_task(session_dir, phase):
    all_files = sorted(glob.glob(os.path.join(session_dir, phase, "**", "*.edf"), recursive=True))
    tasks = defaultdict(list)
    for f in all_files:
        tasks[Path(f).parent.name].append(f)
    return dict(tasks)


def epochs_from_files(edf_files, resample=256.0, tmin=-0.2, tmax=0.8, baseline=(-0.2, 0.0),
                      notch=(50,), bp=(0.1, 15.0), decim=1, max_epochs=None, max_files=None):
    Xs, ys, info_ref = [], [], None
    n_ep_total = 0

    for fi, f in enumerate(edf_files):
        if max_files is not None and fi >= max_files:
            break

        try:
            raw = mne.io.read_raw_edf(f, preload=True, verbose=False)
        except (IndexError, ValueError, RuntimeError) as e:
            print(f"[SKIP] Cannot read {f}: {e}")
            continue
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
            code_t, code_n = lower.get("target"), lower.get("non") or lower.get("nontarget")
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

        ep = mne.Epochs(raw, events, event_id=event_id, tmin=tmin, tmax=tmax,
                        baseline=baseline, preload=True, picks="eeg", decim=decim, verbose=False)

        if len(ep) == 0:
            continue
        if max_epochs is not None and n_ep_total + len(ep) > max_epochs:
            take = max_epochs - n_ep_total
            if take <= 0:
                break
            ep = ep[:take]

        n_ep_total += len(ep)
        data = ep.get_data()

        if info_ref is None:
            info_ref = ep.info
        elif list(ep.ch_names) != list(info_ref.ch_names):
            # Align channels to info_ref when channel sets differ across files
            ch_to_idx = {ch: i for i, ch in enumerate(ep.ch_names)}
            aligned = np.zeros((data.shape[0], len(info_ref.ch_names), data.shape[2]),
                               dtype=data.dtype)
            for i, ch in enumerate(info_ref.ch_names):
                if ch in ch_to_idx:
                    aligned[:, i, :] = data[:, ch_to_idx[ch], :]
            data = aligned

        Xs.append(data)
        ys.append(ep.events[:, 2])

        if max_epochs is not None and n_ep_total >= max_epochs:
            break

    if not Xs:
        raise RuntimeError("No epochs were created.")
    return np.concatenate(Xs), np.concatenate(ys).astype(np.int32), info_ref


def select_channels(X, info, target_channels=BASE_CHS):
    ch_to_idx = {ch: i for i, ch in enumerate(info.ch_names)}
    n_epochs, _, n_times = X.shape
    X_sel = np.zeros((n_epochs, len(target_channels), n_times), dtype=X.dtype)
    for i, ch in enumerate(target_channels):
        if ch in ch_to_idx:
            X_sel[:, i, :] = X[:, ch_to_idx[ch], :]
    return X_sel


def extract_features(model, X, batch_size=64, device='cpu'):
    model = model.to(device).eval()
    X_tensor = torch.from_numpy(X).float()
    feats = []
    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i+batch_size].to(device)
            feats.append(model(batch).cpu().numpy())
    return np.concatenate(feats).astype(np.float32)


def process_subject_session(session_dir, sub_out, args, extractor, device, mode="general", task_name=None):
    subject = Path(session_dir).parent.name

    if mode == "general":
        tr_list, te_list = edf_list(session_dir, "Train"), edf_list(session_dir, "Test")
        prefix = subject
    else:
        tr_tasks, te_tasks = edf_list_by_task(session_dir, "Train"), edf_list_by_task(session_dir, "Test")
        tr_list, te_list = tr_tasks.get(task_name, []), te_tasks.get(task_name, [])
        prefix = f"{subject}_{task_name}"

    if not tr_list or not te_list:
        print(f"  No Train/Test EDF files found for {prefix}")
        return None

    # Skip if output files already exist
    train_path = sub_out / f"{prefix}_train_features.npz"
    test_path = sub_out / f"{prefix}_test_features.npz"
    if train_path.exists() and test_path.exists():
        print(f"  SKIP {prefix} (features already exist)")
        return "skipped"

    print(f"  Processing {prefix} ({len(tr_list)} train, {len(te_list)} test files)")

    try:
        Xtr_e, ytr, info = epochs_from_files(tr_list, decim=args.decim,
                                              max_epochs=args.max_epochs_train, max_files=args.max_files_train)
        Xte_e, yte, _ = epochs_from_files(te_list, decim=args.decim,
                                           max_epochs=args.max_epochs_test, max_files=args.max_files_test)
    except RuntimeError as e:
        print(f"  Error: {e}")
        return None

    Xtr, Xte = select_channels(Xtr_e, info), select_channels(Xte_e, info)
    Ftr = extract_features(extractor, Xtr, args.batch_size, device)
    Fte = extract_features(extractor, Xte, args.batch_size, device)

    sub_out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(sub_out / f"{prefix}_train_features.npz", X=Ftr, y=ytr)
    np.savez_compressed(sub_out / f"{prefix}_test_features.npz", X=Fte, y=yte)

    meta = {
        "subject": subject, "task": task_name if mode == "task" else "all",
        "sfreq": float(info["sfreq"]), "base_channels": BASE_CHS,
        "decim": args.decim, "n_train_epochs": len(ytr), "n_test_epochs": len(yte),
        "feature_dim": Ftr.shape[1],
        "pretrained_model": args.pretrained_model if args.pretrained else None,
        "finetuned_model_dir": args.finetuned_model_dir,
    }
    (sub_out / f"{prefix}_features_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"    Train: {Ftr.shape}, Test: {Fte.shape}, Pos-rate: {ytr.mean():.4f}/{yte.mean():.4f}")
    return {"train_shape": Ftr.shape, "test_shape": Fte.shape}


def get_all_tasks(study_path):
    tasks = set()
    for session_dir in glob.glob(os.path.join(study_path, "*", "SE*")):
        for phase in ["Train", "Test"]:
            for task_dir in glob.glob(os.path.join(session_dir, phase, "*")):
                if os.path.isdir(task_dir):
                    tasks.add(os.path.basename(task_dir))
    return sorted(tasks)


def extract_from_cache(cache_dir, study, out_base, extractor, device, batch_size=64):
    """Extract features from preprocessed cached .npz files (fast path)."""
    cache_study = Path(cache_dir) / study
    if not cache_study.exists():
        raise ValueError(f"Cache directory not found: {cache_study}")

    npz_files = sorted(cache_study.glob("*.npz"))
    if not npz_files:
        raise ValueError(f"No cached .npz files in {cache_study}")

    # First pass: index all files by (subject, task) to find valid pairs
    file_index = {}  # (subject, task) -> {"train": path, "test": path}
    for npz_path in npz_files:
        stem = npz_path.stem  # e.g. K_01_SE001_train or K_01_SE001_train_AD
        parts = stem.split("_")

        phase_idx = None
        for i, p in enumerate(parts):
            if p in ("train", "test"):
                phase_idx = i
                break
        if phase_idx is None:
            continue

        subject = "_".join(parts[:phase_idx - 1])
        phase = parts[phase_idx]
        task = "_".join(parts[phase_idx + 1:]) if phase_idx + 1 < len(parts) else None

        key = (subject, task)
        if key not in file_index:
            file_index[key] = {}
        file_index[key][phase] = npz_path

    # Second pass: only process entries that have both train AND test
    n_processed, n_skipped = 0, 0

    for (subject, task), phases in sorted(file_index.items(), key=lambda x: (x[0][0], x[0][1] or "")):
        if "train" not in phases or "test" not in phases:
            continue

        if task:
            sub_out = out_base / task
            prefix = f"{subject}_{task}"
        else:
            sub_out = out_base / "general"
            prefix = subject

        for phase in ("train", "test"):
            out_file = sub_out / f"{prefix}_{phase}_features.npz"
            if out_file.exists():
                n_skipped += 1
                continue

            data = np.load(phases[phase])
            X, y = data["X"].astype(np.float32), data["y"]
            data.close()

            F = extract_features(extractor, X, batch_size, device)

            sub_out.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_file, X=F, y=y)
            n_processed += 1
            print(f"  {prefix}_{phase}: {X.shape[0]} epochs -> {F.shape}")

    return n_processed, n_skipped


def main():
    ap = argparse.ArgumentParser(description="Extract EEGNet features (transfer learning)")
    ap.add_argument("--study-path", required=True,
                    help="Path to raw Study directory OR study name (e.g. StudyK) when using --cache-dir")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--cache-dir", type=str, default=None,
                    help="Path to preprocessed cache (Data/Preprocessed). Skips raw EDF reading.")
    ap.add_argument("--decim", type=int, default=1)
    ap.add_argument("--max-files-train", type=int, default=None)
    ap.add_argument("--max-files-test", type=int, default=None)
    ap.add_argument("--max-epochs-train", type=int, default=None)
    ap.add_argument("--max-epochs-test", type=int, default=None)
    ap.add_argument("--pretrained", action="store_true", default=True)
    ap.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    ap.add_argument("--pretrained-model", type=str, default="EEGNetv4_Lee2019_MI", choices=PRETRAINED_MODELS)
    ap.add_argument("--finetuned-model-dir", type=str, default=None,
                    help="Path to directory with finetuned model (eegnet_global_local.pt/.json). Overrides --pretrained.")
    ap.add_argument("--F1", type=int, default=8)
    ap.add_argument("--D", type=int, default=2)
    ap.add_argument("--kernel-length", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device

    out_base = Path(args.outdir)

    # Load model
    if args.finetuned_model_dir:
        model, cfg = load_finetuned_eegnet(args.finetuned_model_dir)
        n_chans = cfg.get("n_chans", 16)
        n_times = cfg.get("n_times", 257)
    elif args.pretrained:
        # Need to probe dimensions from data
        n_chans, n_times = len(BASE_CHS), 257  # defaults, overridden below if raw path
        model, cfg = load_pretrained_eegnet(args.pretrained_model, n_chans, n_times)
    else:
        n_chans, n_times = len(BASE_CHS), 257
        model = EEGNetv4(n_chans, 2, n_times, F1=args.F1, D=args.D, F2=args.F1*args.D, kernel_length=args.kernel_length)
        cfg = {}

    extractor = create_feature_extractor(model).to(device)
    print(f"Device: {device}")

    # ── Fast path: use preprocessed cache ──
    if args.cache_dir:
        study = Path(args.study_path).name  # e.g. "StudyK"
        print(f"Using cached epochs from {args.cache_dir}/{study}")

        out_base.mkdir(parents=True, exist_ok=True)
        (out_base / "model_info.json").write_text(json.dumps({
            "pretrained": args.pretrained,
            "pretrained_model": args.pretrained_model if args.pretrained else None,
            "finetuned_model_dir": args.finetuned_model_dir,
            "n_chans": n_chans, "n_times": n_times,
        }, indent=2))

        n_processed, n_skipped = extract_from_cache(
            args.cache_dir, study, out_base, extractor, device, args.batch_size)

        print(f"\nDone! Processed: {n_processed}, Skipped: {n_skipped}")
        print(f"Output: {out_base}")
        return

    # ── Slow path: read raw EDF files ──
    study_path = Path(args.study_path)
    if not study_path.exists():
        raise ValueError(f"Study path does not exist: {study_path}")

    study_name = study_path.name.replace("Study", "").replace("study", "")
    subject_dirs = sorted(glob.glob(str(study_path / f"{study_name}_*")))

    if not subject_dirs:
        raise ValueError(f"No subject directories found in {study_path}")

    print(f"Found {len(subject_dirs)} subjects in {study_path}")

    all_tasks = get_all_tasks(str(study_path))
    print(f"Found tasks: {all_tasks}")

    # Probe data dimensions from first file
    first_session = sorted(glob.glob(os.path.join(subject_dirs[0], "SE*")))[0]
    X_probe, _, info_probe = epochs_from_files(edf_list(first_session, "Train")[:1], max_epochs=10, max_files=1)
    X_probe = select_channels(X_probe, info_probe)
    n_chans, n_times = len(BASE_CHS), X_probe.shape[2]
    print(f"Data: {n_chans} channels, {n_times} samples, {int(info_probe['sfreq'])} Hz")

    # Rebuild model/extractor with correct dimensions if using pretrained (slow path)
    if not args.finetuned_model_dir:
        if args.pretrained:
            model, cfg = load_pretrained_eegnet(args.pretrained_model, n_chans, n_times)
        else:
            model = EEGNetv4(n_chans, 2, n_times, F1=args.F1, D=args.D, F2=args.F1*args.D, kernel_length=args.kernel_length)
        extractor = create_feature_extractor(model).to(device)

    test_feat = extract_features(extractor, X_probe[:2], device=device)
    print(f"Feature dimension: {test_feat.shape[1]}")

    out_base.mkdir(parents=True, exist_ok=True)
    (out_base / "model_info.json").write_text(json.dumps({
        "pretrained": args.pretrained, "pretrained_model": args.pretrained_model if args.pretrained else None,
        "finetuned_model_dir": args.finetuned_model_dir,
        "n_chans": n_chans, "n_times": n_times, "feature_dim": test_feat.shape[1],
    }, indent=2))

    n_failures = 0
    n_skipped = 0
    n_processed = 0

    for subject_path in subject_dirs:
        subject = os.path.basename(subject_path)
        print(f"\n{'='*60}\nProcessing subject: {subject}\n{'='*60}")

        for session_dir in sorted(glob.glob(os.path.join(subject_path, "SE*"))):
            print(f"\n  Session: {os.path.basename(session_dir)}")

            print(f"\n  [GENERAL - All tasks combined]")
            result = process_subject_session(session_dir, out_base / "general", args, extractor, device, mode="general")
            if result == "skipped":
                n_skipped += 1
            elif result is None:
                n_failures += 1
            else:
                n_processed += 1

            tr_tasks = edf_list_by_task(session_dir, "Train")
            te_tasks = edf_list_by_task(session_dir, "Test")
            common_tasks = set(tr_tasks.keys()) & set(te_tasks.keys())

            for task_name in sorted(common_tasks):
                print(f"\n  [TASK: {task_name}]")
                result = process_subject_session(session_dir, out_base / task_name, args, extractor, device, mode="task", task_name=task_name)
                if result == "skipped":
                    n_skipped += 1
                elif result is None:
                    n_failures += 1
                else:
                    n_processed += 1

    print(f"\n{'='*60}")
    print(f"Feature extraction complete!")
    print(f"  Processed: {n_processed}")
    print(f"  Skipped (already existed): {n_skipped}")
    print(f"  Failed: {n_failures}")
    print(f"Output: {out_base}")
    print(f"{'='*60}")

    import sys
    sys.exit(n_failures)


if __name__ == "__main__":
    main()