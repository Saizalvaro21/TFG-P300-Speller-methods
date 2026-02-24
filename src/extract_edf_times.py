"""Extract per-subject timing information from raw EDF files for ITR computation.

Reads the bigP3BCI database and extracts, for each subject/task:
  - SOA (Stimulus Onset Asynchrony) from inter-stimulus intervals
  - Number of characters spelled (detected from timing gaps between trials)
  - Time per character selection (mean inter-character interval)

The timing is extracted from the StimulusBegin channel (or annotations) in the
test-phase EDF files.  Results are saved to Data/subject_times.csv.

Wolpaw ITR formula used downstream (study_summary.py):
    B = log2(N) + P*log2(P) + (1-P)*log2((1-P)/(N-1))   [bits/selection]
    ITR = B * 60 / T                                       [bits/min]
where T = time_per_char_s (extracted here).

Usage:
    python extract_edf_times.py \\
        --data-base-path "/media/.../bigP3BCI-data"
    python extract_edf_times.py \\
        --data-base-path "/media/.../bigP3BCI-data" --studies StudyK StudyA
"""

import os
import sys
import glob
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import mne

mne.set_log_level("ERROR")

ALL_STUDIES = [
    "StudyK", "StudyA", "StudyB", "StudyC", "StudyD", "StudyE",
    "StudyF", "StudyG", "StudyH", "StudyI", "StudyJ", "StudyL",
    "StudyN", "StudyO", "StudyQ", "StudyR", "StudyS1", "StudyS2",
]


# ---------------------------------------------------------------------------
# Event extraction (mirrors eegnet_feature_extractor.py logic)
# ---------------------------------------------------------------------------

def _extract_events(raw):
    """Return (n_events, 3) array [sample, 0, label] or None."""
    if {"StimulusBegin", "StimulusType"}.issubset(set(raw.ch_names)):
        sb = raw.copy().pick(["StimulusBegin"]).get_data().ravel()
        st = raw.copy().pick(["StimulusType"]).get_data().ravel()
        onsets = np.where((sb[:-1] < 0.5) & (sb[1:] >= 0.5))[0] + 1
        if onsets.size == 0:
            return None
        labels = (st[onsets] > 0).astype(int)
        return np.column_stack([onsets, np.zeros_like(onsets), labels]).astype(int)

    try:
        events, ann = mne.events_from_annotations(raw, verbose=False)
    except Exception:
        return None
    lower = {k.lower(): v for k, v in ann.items()}
    code_t = lower.get("target")
    code_n = lower.get("non") or lower.get("nontarget")
    if code_t is None or code_n is None:
        return None
    keep = np.isin(events[:, 2], [code_n, code_t])
    events = events[keep]
    events[:, 2] = np.where(events[:, 2] == code_t, 1, 0)
    return events if len(events) > 0 else None


# ---------------------------------------------------------------------------
# Single-file timing analysis
# ---------------------------------------------------------------------------

def _analyze_edf(edf_path):
    """Extract timing metrics from one EDF file.  Returns dict or None."""
    try:
        raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    except Exception as e:
        print(f"    [SKIP] {edf_path}: {e}")
        return None

    sfreq = raw.info["sfreq"]
    duration_s = raw.n_times / sfreq

    raw.rename_channels(
        lambda s: s.replace("EEG_", "") if s.startswith("EEG_") else s
    )
    if "P08" in raw.ch_names and "PO8" not in raw.ch_names:
        mne.rename_channels(raw.info, {"P08": "PO8"})

    events = _extract_events(raw)
    del raw
    if events is None or len(events) < 2:
        return None

    event_times = events[:, 0] / sfreq
    intervals = np.diff(event_times)

    # SOA: median of intra-character intervals (lower 75-th percentile
    # to exclude inter-character gaps)
    sorted_iv = np.sort(intervals)
    cutoff = max(1, int(len(sorted_iv) * 0.75))
    soa = float(np.median(sorted_iv[:cutoff]))

    # Character boundaries = gaps >> SOA (inter-character pause + feedback)
    gap_threshold = max(3 * soa, 0.8)
    char_gaps = np.where(intervals > gap_threshold)[0]
    n_chars = len(char_gaps) + 1

    if n_chars > 1:
        starts = [event_times[0]]
        for idx in char_gaps:
            starts.append(event_times[idx + 1])
        time_per_char = float(np.mean(np.diff(starts)))
    else:
        time_per_char = duration_s

    return {
        "file_duration_s": duration_s,
        "n_events": len(events),
        "n_targets": int(events[:, 2].sum()),
        "soa_ms": soa * 1000,
        "n_characters": n_chars,
        "time_per_char_s": time_per_char,
        "events_per_char": len(events) / n_chars,
    }


# ---------------------------------------------------------------------------
# Multi-file aggregation
# ---------------------------------------------------------------------------

def _aggregate_files(edf_files):
    """Aggregate timing from several EDF files.  Returns dict or None."""
    results = [r for f in edf_files if (r := _analyze_edf(f)) is not None]
    if not results:
        return None

    total_chars = sum(r["n_characters"] for r in results)
    total_events = sum(r["n_events"] for r in results)

    if total_chars == 0:
        return None

    weighted_time = (
        sum(r["time_per_char_s"] * r["n_characters"] for r in results) / total_chars
    )

    return {
        "n_files": len(edf_files),
        "total_duration_s": sum(r["file_duration_s"] for r in results),
        "n_events": total_events,
        "n_targets": sum(r["n_targets"] for r in results),
        "soa_ms": float(np.mean([r["soa_ms"] for r in results])),
        "n_characters": total_chars,
        "time_per_char_s": weighted_time,
        "events_per_char": total_events / total_chars,
    }


# ---------------------------------------------------------------------------
# Helpers copied from eegnet_feature_extractor.py
# ---------------------------------------------------------------------------

def _edf_list(session_dir, phase):
    return sorted(
        glob.glob(os.path.join(session_dir, phase, "**", "*.edf"), recursive=True)
    )


def _edf_list_by_task(session_dir, phase):
    all_files = sorted(
        glob.glob(os.path.join(session_dir, phase, "**", "*.edf"), recursive=True)
    )
    tasks = defaultdict(list)
    for f in all_files:
        tasks[Path(f).parent.name].append(f)
    return dict(tasks)


# ---------------------------------------------------------------------------
# Study-level processing
# ---------------------------------------------------------------------------

def _process_study(study_path, study_name):
    letter = study_name.replace("Study", "")
    subject_dirs = sorted(glob.glob(str(study_path / f"{letter}_*")))
    if not subject_dirs:
        print(f"  No subjects in {study_path}")
        return []

    records = []

    for subj_path in subject_dirs:
        subject = os.path.basename(subj_path)
        sessions = sorted(glob.glob(os.path.join(subj_path, "SE*")))

        general_results, task_results = [], defaultdict(list)

        for sess in sessions:
            # ---- general (all test EDFs) ----
            test_files = _edf_list(sess, "Test")
            if test_files:
                agg = _aggregate_files(test_files)
                if agg:
                    general_results.append(agg)

            # ---- per-task ----
            for task_name, files in _edf_list_by_task(sess, "Test").items():
                if task_name == "Test":
                    continue
                agg = _aggregate_files(files)
                if agg:
                    task_results[task_name].append(agg)

        # Aggregate across sessions
        def _merge(results, task_label):
            tc = sum(r["n_characters"] for r in results)
            if tc == 0:
                return None
            return {
                "study": study_name,
                "subject": subject,
                "task": task_label,
                "n_files": sum(r["n_files"] for r in results),
                "total_duration_s": sum(r["total_duration_s"] for r in results),
                "n_events": sum(r["n_events"] for r in results),
                "n_targets": sum(r["n_targets"] for r in results),
                "soa_ms": float(np.mean([r["soa_ms"] for r in results])),
                "n_characters": tc,
                "time_per_char_s": sum(
                    r["time_per_char_s"] * r["n_characters"] for r in results
                ) / tc,
                "events_per_char": sum(r["n_events"] for r in results) / tc,
            }

        if general_results:
            rec = _merge(general_results, "general")
            if rec:
                records.append(rec)
                print(
                    f"    {subject}/general: {rec['n_characters']} chars, "
                    f"T={rec['time_per_char_s']:.2f}s, SOA={rec['soa_ms']:.1f}ms"
                )

        for task_name, results in sorted(task_results.items()):
            rec = _merge(results, task_name)
            if rec:
                records.append(rec)
                print(
                    f"    {subject}/{task_name}: {rec['n_characters']} chars, "
                    f"T={rec['time_per_char_s']:.2f}s, SOA={rec['soa_ms']:.1f}ms"
                )

    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Extract per-subject timing from EDF files for ITR computation"
    )
    ap.add_argument(
        "--data-base-path", required=True,
        help="Path to bigP3BCI-data/ directory containing Study* folders",
    )
    ap.add_argument(
        "--output", type=str, default=None,
        help="Output CSV path (default: Data/subject_times.csv)",
    )
    ap.add_argument(
        "--studies", nargs="*", default=None,
        help="Subset of studies to process (default: all 18)",
    )
    args = ap.parse_args()

    data_base = Path(args.data_base_path)
    if not data_base.exists():
        print(f"Error: database path not found: {data_base}")
        print("Make sure the external drive is mounted.")
        return 1

    project_dir = Path(__file__).resolve().parent.parent
    output_path = (
        Path(args.output) if args.output
        else project_dir / "Data" / "subject_times.csv"
    )
    studies = args.studies or ALL_STUDIES

    print("Extracting EDF timing information")
    print(f"  Database: {data_base}")
    print(f"  Output:   {output_path}")
    print(f"  Studies:  {studies}")

    all_records = []
    for study_name in studies:
        study_path = data_base / study_name
        if not study_path.exists():
            print(f"\n  Warning: {study_path} not found, skipping")
            continue

        print(f"\n{'=' * 60}\n{study_name}\n{'=' * 60}")
        recs = _process_study(study_path, study_name)
        all_records.extend(recs)
        print(f"  {study_name}: {len(recs)} timing records")

    if not all_records:
        print("\nNo timing data extracted!")
        return 1

    df = pd.DataFrame(all_records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"\n{'=' * 60}")
    print(f"Saved {len(df)} records to {output_path}")
    print(f"\nSummary by study:")
    summary = df.groupby("study").agg(
        n_subjects=("subject", "nunique"),
        mean_soa_ms=("soa_ms", "mean"),
        mean_time_per_char=("time_per_char_s", "mean"),
        mean_events_per_char=("events_per_char", "mean"),
    )
    print(summary.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
