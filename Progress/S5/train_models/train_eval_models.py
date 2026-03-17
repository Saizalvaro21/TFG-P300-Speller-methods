# train_eval_models.py

import json
import numpy as np
import pandas as pd
from pathlib import Path
from argparse import ArgumentParser
from joblib import dump
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, balanced_accuracy_score, classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# Build list of estimators with their parameter grids -- EUREKA-2025-repo
def build_estimators(linear_only=False):
    ests = []
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    lr_params = {"clf__C": np.logspace(-3, 2, 6), "clf__solver": ["liblinear", "lbfgs"]}
    ests.append((lr, lr_params, "lr"))
    
    if not linear_only:
        svc = SVC(kernel="rbf", probability=True, class_weight="balanced")
        svc_params = {"clf__C": np.logspace(-3, 2, 6), "clf__gamma": ["scale", "auto"]}
        ests.append((svc, svc_params, "svc"))
        
        knn = KNeighborsClassifier()
        knn_params = {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"]}
        ests.append((knn, knn_params, "knn"))
        
        dt = DecisionTreeClassifier(class_weight="balanced")
        dt_params = {"clf__max_depth": [3, 5, 7, 9, None]}
        ests.append((dt, dt_params, "dt"))
    
    lda = LinearDiscriminantAnalysis()
    lda_params = {}  # no hyperparameters
    ests.append((lda, lda_params, "lda"))
    
    return ests

# get all tasks to process individually
def get_feature_dirs(study_features_path):
    study_path = Path(study_features_path)
    
    if not study_path.exists():
        raise ValueError(f"Study features path does not exist: {study_path}")
    
    feature_dirs = {}
    
    # Find all subdirectories {general, CB, RC, RD...}
    for subdir in sorted(study_path.iterdir()):
        if subdir.is_dir():
            npz_files = list(subdir.glob("*_train_features.npz"))
            if npz_files:
                feature_dirs[subdir.name] = subdir
    
    return feature_dirs

# Get list of nº subjects -- (en algunos casos se saltan numeros)
def get_subjects_from_dir(feature_dir):
    subjects = set()
    for f in Path(feature_dir).glob("*_train_features.npz"):
        name = f.stem.replace("_train_features", "")
        parts = name.split("_")
        if len(parts) >= 2:
            subject = f"{parts[0]}_{parts[1]}"
            subjects.add(subject)
    
    return sorted(subjects)

# find best classifier (EUREKA-repo) for all tasks
def train_eval_subject(subject, feature_dir, output_dir, task_name, linear_only=False, cv_splits=5):
    feature_dir = Path(feature_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Determine file prefix based on task
    if task_name == "general":
        file_prefix = subject
    else:
        file_prefix = f"{subject}_{task_name}"
    
    train_file = feature_dir / f"{file_prefix}_train_features.npz"
    test_file = feature_dir / f"{file_prefix}_test_features.npz"
    
    if not train_file.exists() or not test_file.exists():
        print(f"    Files not found for {file_prefix}, skipping.")
        return None
    
    # Load data
    tr = np.load(train_file)
    Xtr, ytr = tr["X"], tr["y"]
    te = np.load(test_file)
    Xte, yte = te["X"], te["y"]
    
    print(f"    Train: {Xtr.shape}, Test: {Xte.shape}")
    
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    rows = []
    best_auc = -1
    best_est = None
    best_name = None
    best_grid = None
    
    for clf, params, name in build_estimators(linear_only=linear_only):
        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
        scoring = {
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc"
        }
        grid = GridSearchCV(
            pipe, param_grid=(params or {}),
            scoring=scoring, refit="roc_auc",
            cv=cv, n_jobs=-1, verbose=0
        )
        grid.fit(Xtr, ytr)
        
        y_score_tr = (
            grid.best_estimator_.predict_proba(Xtr)[:, 1]
            if hasattr(grid.best_estimator_, "predict_proba")
            else grid.best_estimator_.decision_function(Xtr)
        )
        
        record = {
            "subject": subject,
            "task": task_name,
            "model": name,
            "cv_best_roc_auc": grid.best_score_,
            "train_auc": roc_auc_score(ytr, y_score_tr),
            "best_params": str(grid.best_params_)
        }
        rows.append(record)
        
        if grid.best_score_ > best_auc:
            best_auc = grid.best_score_
            best_est = grid.best_estimator_
            best_name = name
            best_grid = grid
    
    cv_results_file = output_dir / f"{file_prefix}_results_cv.csv"
    pd.DataFrame(rows).to_csv(cv_results_file, index=False)
    
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, val_idx = next(sss.split(Xtr, ytr))
    best_est.fit(Xtr[tr_idx], ytr[tr_idx])
    
    if hasattr(best_est, "predict_proba"):
        p_val = best_est.predict_proba(Xtr[val_idx])[:, 1]
    else:
        s_val = best_est.decision_function(Xtr[val_idx])
        s = (s_val - s_val.min()) / (s_val.max() - s_val.min() + 1e-9)
        p_val = s
    
    fpr, tpr, thr = roc_curve(ytr[val_idx], p_val)
    thr_opt = float(thr[(tpr - fpr).argmax()])
    
    best_est.fit(Xtr, ytr)
    
    if hasattr(best_est, "predict_proba"):
        p_te = best_est.predict_proba(Xte)[:, 1]
    else:
        s_te = best_est.decision_function(Xte)
        s = (s_te - s_te.min()) / (s_te.max() - s_te.min() + 1e-9)
        p_te = s
    
    y05 = (p_te >= 0.5).astype(int)
    yT = (p_te >= thr_opt).astype(int)
    
    def pack(yhat):
        return dict(
            acc=accuracy_score(yte, yhat),
            bal_acc=balanced_accuracy_score(yte, yhat),
            f1_pos=f1_score(yte, yhat, pos_label=1)
        )
    
    auc = roc_auc_score(yte, p_te)
    
    dump(best_est, output_dir / f"{file_prefix}_model_best.joblib")
    scaler = best_est.named_steps["scaler"]
    dump(scaler, output_dir / f"{file_prefix}_scaler_best.joblib")
    
    cfg = {
        "subject": subject,
        "task": task_name,
        "winner": best_name,
        "thr_opt": thr_opt,
        "cv_auc": best_auc,
        "test_auc": auc
    }
    (output_dir / f"{file_prefix}_best_config.json").write_text(
        json.dumps(cfg, indent=2), encoding="utf-8"
    )
    
    clf = best_est.named_steps["clf"]
    he_ready = isinstance(clf, (LogisticRegression, LinearDiscriminantAnalysis))
    
    result = {
        "subject": subject,
        "task": task_name,
        "winner": best_name,
        "cv_auc": best_auc,
        "test_auc": auc,
        "thr_opt": thr_opt,
        "metrics_05": pack(y05),
        "metrics_opt": pack(yT),
        "he_ready": he_ready
    }
    
    print(f"    Winner: {best_name} | CV AUC: {best_auc:.4f} | Test AUC: {auc:.4f}")
    
    return result


def main():
    ap = ArgumentParser(description="Train and evaluate models on extracted features")
    ap.add_argument("--study-features", required=True,
                    help="Path to study features directory (e.g., inputs/studyA)")
    ap.add_argument("--outdir", required=True,
                    help="Output directory for models and results (e.g., outputs/studyA)")
    ap.add_argument("--linear-only", action="store_true",
                    help="Only use LR/LDA (HE-friendly)")
    ap.add_argument("--cv", type=int, default=5,
                    help="Number of cross-validation splits")
    ap.add_argument("--tasks", type=str, default=None,
                    help="Comma-separated list of tasks to process (default: all)")
    args = ap.parse_args()
    
    study_features = Path(args.study_features)
    out_base = Path(args.outdir)
    
    feature_dirs = get_feature_dirs(study_features)
    
    if not feature_dirs:
        raise ValueError(f"No feature directories found in {study_features}")
    
    print(f"Found feature directories: {list(feature_dirs.keys())}")
    
    if args.tasks:
        selected_tasks = [t.strip() for t in args.tasks.split(",")]
        feature_dirs = {k: v for k, v in feature_dirs.items() if k in selected_tasks}
        print(f"Filtered to tasks: {list(feature_dirs.keys())}")
    
    all_results = []
    
    # Process each task directory
    for task_name, feature_dir in feature_dirs.items():
        print(f"\n{'='*60}")
        print(f"Processing task: {task_name}")
        print(f"{'='*60}")
        
        task_out = out_base / task_name
        task_out.mkdir(parents=True, exist_ok=True)
        
        subjects = get_subjects_from_dir(feature_dir)
        print(f"Found {len(subjects)} subjects: {subjects}")
        
        task_results = []
        
        for subject in subjects:
            print(f"\n  Subject: {subject}")
            
            result = train_eval_subject(
                subject=subject,
                feature_dir=feature_dir,
                output_dir=task_out,
                task_name=task_name,
                linear_only=args.linear_only,
                cv_splits=args.cv
            )
            
            if result:
                task_results.append(result)
                all_results.append(result)
        
        if task_results:
            task_summary = pd.DataFrame([
                {
                    "subject": r["subject"],
                    "task": r["task"],
                    "winner": r["winner"],
                    "cv_auc": r["cv_auc"],
                    "test_auc": r["test_auc"],
                    "test_acc_opt": r["metrics_opt"]["acc"],
                    "test_bal_acc_opt": r["metrics_opt"]["bal_acc"],
                    "test_f1_opt": r["metrics_opt"]["f1_pos"],
                    "he_ready": r["he_ready"]
                }
                for r in task_results
            ])
            task_summary.to_csv(task_out / "task_summary.csv", index=False)
            
            print(f"\n  Task {task_name} Summary:")
            print(f"    Mean CV AUC: {task_summary['cv_auc'].mean():.4f} ± {task_summary['cv_auc'].std():.4f}")
            print(f"    Mean Test AUC: {task_summary['test_auc'].mean():.4f} ± {task_summary['test_auc'].std():.4f}")
    
    if all_results:
        global_summary = pd.DataFrame([
            {
                "subject": r["subject"],
                "task": r["task"],
                "winner": r["winner"],
                "cv_auc": r["cv_auc"],
                "test_auc": r["test_auc"],
                "test_acc_opt": r["metrics_opt"]["acc"],
                "test_bal_acc_opt": r["metrics_opt"]["bal_acc"],
                "test_f1_opt": r["metrics_opt"]["f1_pos"],
                "he_ready": r["he_ready"]
            }
            for r in all_results
        ])
        global_summary.to_csv(out_base / "global_summary.csv", index=False)
        
        print(f"\n{'='*60}")
        print("GLOBAL SUMMARY")
        print(f"{'='*60}")
        
        for task in global_summary["task"].unique():
            task_data = global_summary[global_summary["task"] == task]
            print(f"\n  {task}:")
            print(f"    Subjects: {len(task_data)}")
            print(f"    Mean CV AUC: {task_data['cv_auc'].mean():.4f} ± {task_data['cv_auc'].std():.4f}")
            print(f"    Mean Test AUC: {task_data['test_auc'].mean():.4f} ± {task_data['test_auc'].std():.4f}")
        
        print(f"\nResults saved to: {out_base}")
    
    print(f"\n{'='*60}")
    print("Training and evaluation complete!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()