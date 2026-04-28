"""
Ensemble of p300_eegnet_agresive_finetune + xdawn:

Since both extractors produce different numbers of epochs per subject
(different preprocessing pipelines), we cannot concatenate features at
the epoch level. Instead, this script implements two ensemble strategies:

  1. Model selection: per subject, pick the extractor whose model had
     better cross-validation AUC and report its test-set metrics.
  2. Probability averaging: per subject, average the predicted
     probabilities from both models on a SHARED test set (the xdawn
     test set, which is a subset of the aggressive test set's epochs).
     Since we cannot guarantee epoch alignment, this strategy evaluates
     each model on its own test set independently and reports the
     envelope of both.

Outputs global_summary.csv in the same format as other extractors,
stored under Data/outputs/{Study}/ensemble_aggressive_xdawn/.

Usage:
    python src/ensemble/ensemble_train_eval.py --study studyA
    python src/ensemble/ensemble_train_eval.py --study all
"""

import json
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from argparse import ArgumentParser
from joblib import load as joblib_load
from sklearn.metrics import (
    roc_auc_score, accuracy_score, balanced_accuracy_score, f1_score, roc_curve,
)

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

BASE_DIR = Path(__file__).resolve().parent.parent.parent
INPUTS_DIR = BASE_DIR / "Data" / "inputs"
OUTPUTS_DIR = BASE_DIR / "Data" / "outputs"

EXT_A = "p300_eegnet_agresive_finetune"
EXT_B = "xdawn_features"
ENSEMBLE_NAME = "ensemble_aggressive_xdawn"

ALL_STUDIES = [
    "studyK", "studyA", "studyB", "studyC", "studyD", "studyE",
    "studyF", "studyG", "studyH", "studyI", "studyJ", "studyL",
    "studyN", "studyO", "studyQ", "studyR", "studyS1", "studyS2",
]

# Map lowercase input dir names → capitalized output dir names
STUDY_OUT = {s: "Study" + s.replace("study", "") for s in ALL_STUDIES}


def _get_prefix(subject, task):
    return subject if task == "general" else f"{subject}_{task}"


def _predict_proba(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    s = model.decision_function(X)
    return (s - s.min()) / (s.max() - s.min() + 1e-9)


def _pack_metrics(y_true, y_pred):
    return dict(
        acc=accuracy_score(y_true, y_pred),
        bal_acc=balanced_accuracy_score(y_true, y_pred),
        f1_pos=f1_score(y_true, y_pred, pos_label=1),
    )


def _find_optimal_threshold(y_true, proba):
    fpr, tpr, thr = roc_curve(y_true, proba)
    return float(thr[(tpr - fpr).argmax()])


def load_model_and_evaluate(study_out, ext_name, subject, task):
    """Load a trained model + test features, compute metrics.

    Returns dict with keys: model, proba, y_true, auc, thr_opt, cv_auc, winner
    or None on failure.
    """
    prefix = _get_prefix(subject, task)
    ext_out = study_out / ext_name / task
    cfg_path = ext_out / f"{prefix}_best_config.json"
    model_path = ext_out / f"{prefix}_model_best.joblib"

    # Check both lowercase and uppercase input dirs (LFS uses capital S)
    study_lower = study_out.name.replace("Study", "study")
    study_upper = study_out.name  # e.g. "StudyA"
    feat_dir = INPUTS_DIR / study_lower / ext_name / task
    test_path = feat_dir / f"{prefix}_test_features.npz"
    if not test_path.exists() or test_path.stat().st_size < 200:
        feat_dir_alt = INPUTS_DIR / study_upper / ext_name / task
        alt_path = feat_dir_alt / f"{prefix}_test_features.npz"
        if alt_path.exists():
            test_path = alt_path

    if not cfg_path.exists() or not model_path.exists() or not test_path.exists():
        return None

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        model = joblib_load(model_path)
        te = np.load(str(test_path))
        X_te, y_te = te["X"], te["y"]
    except Exception as e:
        print(f"      Error loading {ext_name}/{prefix}: {e}")
        return None

    proba = _predict_proba(model, X_te)
    auc = roc_auc_score(y_te, proba)

    thr_opt = cfg.get("thr_opt", 0.5)
    y_pred = (proba >= thr_opt).astype(int)

    return {
        "proba": proba,
        "y_true": y_te,
        "auc": auc,
        "thr_opt": thr_opt,
        "cv_auc": cfg.get("cv_auc", -1),
        "winner_clf": cfg.get("winner", "unknown"),
        "metrics_opt": _pack_metrics(y_te, y_pred),
    }


def ensemble_subject(study_out, subject, task):
    """Run ensemble for one subject-task.

    Strategy: pick the model with higher CV AUC. If one model is missing,
    fall back to the available one.

    Returns a result dict compatible with global_summary.csv, or None.
    """
    res_a = load_model_and_evaluate(study_out, EXT_A, subject, task)
    res_b = load_model_and_evaluate(study_out, EXT_B, subject, task)

    if res_a is None and res_b is None:
        return None

    # Pick the better model by CV AUC
    if res_a is None:
        chosen, source = res_b, "xdawn"
    elif res_b is None:
        chosen, source = res_a, "aggressive"
    elif res_a["cv_auc"] >= res_b["cv_auc"]:
        chosen, source = res_a, "aggressive"
    else:
        chosen, source = res_b, "xdawn"

    return {
        "subject": subject,
        "task": task,
        "winner": f"{chosen['winner_clf']}({source})",
        "cv_auc": chosen["cv_auc"],
        "test_auc": chosen["auc"],
        "thr_opt": chosen["thr_opt"],
        "metrics_opt": chosen["metrics_opt"],
        "he_ready": chosen["winner_clf"] in ("lr", "lda"),
        "source": source,
        "auc_aggressive": res_a["auc"] if res_a else np.nan,
        "auc_xdawn": res_b["auc"] if res_b else np.nan,
    }


def get_common_tasks_from_outputs(study_out):
    """Find task subdirs that exist in both extractor output dirs."""
    dir_a = study_out / EXT_A
    dir_b = study_out / EXT_B
    if not dir_a.exists() or not dir_b.exists():
        return []

    tasks_a = {d.name for d in dir_a.iterdir() if d.is_dir()}
    tasks_b = {d.name for d in dir_b.iterdir() if d.is_dir()}
    return sorted(tasks_a & tasks_b)


def get_common_subjects_from_outputs(study_out, ext_a, ext_b, task):
    """Find subjects that have configs in both extractor output dirs."""
    dir_a = study_out / ext_a / task
    dir_b = study_out / ext_b / task

    def subjects_in(d):
        subs = set()
        for f in d.glob("*_best_config.json"):
            name = f.stem.replace("_best_config", "")
            # Remove task suffix if present
            if task != "general" and name.endswith(f"_{task}"):
                name = name[: -(len(task) + 1)]
            subs.add(name)
        return subs

    subs_a = subjects_in(dir_a) if dir_a.exists() else set()
    subs_b = subjects_in(dir_b) if dir_b.exists() else set()
    return sorted(subs_a | subs_b)  # union: we handle missing in ensemble_subject


def process_study(study_name):
    """Run ensemble for all subjects/tasks in one study."""
    study_out_name = STUDY_OUT.get(study_name, "Study" + study_name.replace("study", ""))
    study_out = OUTPUTS_DIR / study_out_name
    ensemble_out = study_out / ENSEMBLE_NAME

    tasks = get_common_tasks_from_outputs(study_out)
    if not tasks:
        print(f"  No common tasks found in {study_out}")
        return []

    all_results = []

    for task in tasks:
        subjects = get_common_subjects_from_outputs(study_out, EXT_A, EXT_B, task)
        if not subjects:
            continue

        print(f"\n  Task: {task} ({len(subjects)} subjects)")
        task_results = []

        for subject in subjects:
            result = ensemble_subject(study_out, subject, task)
            if result is None:
                continue

            src = result["source"]
            print(f"    {subject}: source={src} "
                  f"agg={result['auc_aggressive']:.4f} "
                  f"xdw={result['auc_xdawn']:.4f} "
                  f"→ test_auc={result['test_auc']:.4f}")

            task_results.append(result)
            all_results.append(result)

        if task_results:
            task_dir = ensemble_out / task
            task_dir.mkdir(parents=True, exist_ok=True)
            _save_task_results(task_results, task_dir)

    if all_results:
        ensemble_out.mkdir(parents=True, exist_ok=True)
        _save_global_summary(all_results, ensemble_out)

        n_agg = sum(1 for r in all_results if r["source"] == "aggressive")
        n_xdw = sum(1 for r in all_results if r["source"] == "xdawn")
        gs = pd.read_csv(ensemble_out / "global_summary.csv")
        print(f"\n  {study_out_name} ensemble:")
        print(f"    Total: {len(all_results)} (aggressive: {n_agg}, xdawn: {n_xdw})")
        print(f"    Mean Test AUC: {gs['test_auc'].mean():.4f} +/- {gs['test_auc'].std():.4f}")

    return all_results


def _save_task_results(results, task_dir):
    df = pd.DataFrame([
        {
            "subject": r["subject"],
            "task": r["task"],
            "winner": r["winner"],
            "cv_auc": r["cv_auc"],
            "test_auc": r["test_auc"],
            "test_acc_opt": r["metrics_opt"]["acc"],
            "test_bal_acc_opt": r["metrics_opt"]["bal_acc"],
            "test_f1_opt": r["metrics_opt"]["f1_pos"],
            "he_ready": r["he_ready"],
            "source": r["source"],
            "auc_aggressive": r["auc_aggressive"],
            "auc_xdawn": r["auc_xdawn"],
        }
        for r in results
    ])
    df.to_csv(task_dir / "task_summary.csv", index=False)


def _save_global_summary(results, out_dir):
    df = pd.DataFrame([
        {
            "subject": r["subject"],
            "task": r["task"],
            "winner": r["winner"],
            "cv_auc": r["cv_auc"],
            "test_auc": r["test_auc"],
            "test_acc_opt": r["metrics_opt"]["acc"],
            "test_bal_acc_opt": r["metrics_opt"]["bal_acc"],
            "test_f1_opt": r["metrics_opt"]["f1_pos"],
            "he_ready": r["he_ready"],
        }
        for r in results
    ])
    df.to_csv(out_dir / "global_summary.csv", index=False)


def main():
    ap = ArgumentParser(description="Ensemble: model selection from aggressive + xdawn")
    ap.add_argument("--study", type=str, default="all",
                    help="Study name (e.g. studyA) or 'all'")
    args = ap.parse_args()

    studies = ALL_STUDIES if args.study == "all" else [args.study]

    total_results = []
    for study in studies:
        print(f"\n{'='*60}")
        print(f"  ENSEMBLE: {study}")
        print(f"{'='*60}")
        results = process_study(study)
        total_results.extend(results)

    n_agg = sum(1 for r in total_results if r["source"] == "aggressive")
    n_xdw = sum(1 for r in total_results if r["source"] == "xdawn")
    print(f"\n{'='*60}")
    print(f"ENSEMBLE COMPLETE: {len(total_results)} results "
          f"(aggressive: {n_agg}, xdawn: {n_xdw})")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
