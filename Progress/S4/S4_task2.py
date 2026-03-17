import os
import glob
import json
import argparse
from pathlib import Path
import numpy as np
import mne
import json, numpy as np, pandas as pd
from pathlib import Path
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


def get_optimal_threshold(estimator, Xtr, ytr, test_size=0.2, random_state=42):
    """
    Encuentra el threshold óptimo usando StratifiedShuffleSplit.
    """
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    tr_idx, val_idx = next(sss.split(Xtr, ytr))
    
    estimator.fit(Xtr[tr_idx], ytr[tr_idx])
    
    if hasattr(estimator, "predict_proba"):
        p_val = estimator.predict_proba(Xtr[val_idx])[:, 1]
    else:
        s_val = estimator.decision_function(Xtr[val_idx])
        s = (s_val - s_val.min()) / (s_val.max() - s_val.min() + 1e-9)
        p_val = s
    
    fpr, tpr, thresholds = roc_curve(ytr[val_idx], p_val)
    threshold_opt = float(thresholds[(tpr - fpr).argmax()])
    
    return threshold_opt


in_64 = Path("./inputs/SE001_timewin64")
in_xdawn = Path("./inputs/SE001_xdawn")
out_dir = Path("./outputs/classification_results")
out_dir.mkdir(parents=True, exist_ok=True)

subjects = [f"A_{str(i).zfill(2)}" for i in range(1, 20)]

IN = in_64

all_results = []

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", 
           "f1": "f1", "roc_auc": "roc_auc"}

for subject in subjects:
    print(f"\nProcessing {subject}")
    
    features_file = IN / f"{subject}_test_features.npz"
    if not features_file.exists():
        print(f"File not found: {features_file}")
        continue

    tr = np.load(IN / f"{subject}_train_features.npz")
    Xtr, ytr = tr["X"], tr["y"]
    te = np.load(features_file)
    Xte, yte = te["X"], te["y"]

    # LDA
    lda = LinearDiscriminantAnalysis()
    pipe_lda = Pipeline([("scaler", StandardScaler()), ("clf", lda)])
    grid_lda = GridSearchCV(pipe_lda, param_grid={}, scoring=scoring, 
                            refit="roc_auc", cv=cv, n_jobs=-1, verbose=0)
    grid_lda.fit(Xtr, ytr)
    
    best_lda = grid_lda.best_estimator_
    thr_lda = get_optimal_threshold(best_lda, Xtr, ytr)
    
    best_lda.fit(Xtr, ytr)
    
    if hasattr(best_lda, "predict_proba"):
        p_te_lda = best_lda.predict_proba(Xte)[:, 1]
        y_score_tr_lda = best_lda.predict_proba(Xtr)[:, 1]
    else:
        s_te = best_lda.decision_function(Xte)
        s = (s_te - s_te.min()) / (s_te.max() - s_te.min() + 1e-9)
        p_te_lda = s
        y_score_tr_lda = best_lda.decision_function(Xtr)
    
    y_pred_lda = (p_te_lda >= thr_lda).astype(int)
    
    result_lda = {
        "subject": subject,
        "model": "lda",
        "cv_best_roc_auc": grid_lda.best_score_,
        "train_auc": roc_auc_score(ytr, y_score_tr_lda),
        "test_auc": roc_auc_score(yte, p_te_lda),
        "test_acc": accuracy_score(yte, y_pred_lda),
        "test_prec": precision_score(yte, y_pred_lda, zero_division=0),
        "test_rec": recall_score(yte, y_pred_lda, zero_division=0),
        "test_f1": f1_score(yte, y_pred_lda, zero_division=0),
        "test_bacc": balanced_accuracy_score(yte, y_pred_lda),
        "threshold": thr_lda,
        "best_params": grid_lda.best_params_
    }
    all_results.append(result_lda)
    
    # Logistic Regression
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")
    lr_params = {"clf__C": np.logspace(-3, 2, 6), "clf__solver": ["liblinear", "lbfgs"]}
    pipe_lr = Pipeline([("scaler", StandardScaler()), ("clf", lr)])
    grid_lr = GridSearchCV(pipe_lr, param_grid=lr_params, scoring=scoring, 
                           refit="roc_auc", cv=cv, n_jobs=-1, verbose=0)
    grid_lr.fit(Xtr, ytr)
    
    best_lr = grid_lr.best_estimator_
    thr_lr = get_optimal_threshold(best_lr, Xtr, ytr)
    
    best_lr.fit(Xtr, ytr)
    
    if hasattr(best_lr, "predict_proba"):
        p_te_lr = best_lr.predict_proba(Xte)[:, 1]
        y_score_tr_lr = best_lr.predict_proba(Xtr)[:, 1]
    else:
        s_te = best_lr.decision_function(Xte)
        s = (s_te - s_te.min()) / (s_te.max() - s_te.min() + 1e-9)
        p_te_lr = s
        y_score_tr_lr = best_lr.decision_function(Xtr)
    
    y_pred_lr = (p_te_lr >= thr_lr).astype(int)
    
    result_lr = {
        "subject": subject,
        "model": "lr",
        "cv_best_roc_auc": grid_lr.best_score_,
        "train_auc": roc_auc_score(ytr, y_score_tr_lr),
        "test_auc": roc_auc_score(yte, p_te_lr),
        "test_acc": accuracy_score(yte, y_pred_lr),
        "test_prec": precision_score(yte, y_pred_lr, zero_division=0),
        "test_rec": recall_score(yte, y_pred_lr, zero_division=0),
        "test_f1": f1_score(yte, y_pred_lr, zero_division=0),
        "test_bacc": balanced_accuracy_score(yte, y_pred_lr),
        "threshold": thr_lr,
        "best_params": grid_lr.best_params_
    }
    all_results.append(result_lr)
    
    print(f"LDA - CV: {result_lda['cv_best_roc_auc']:.4f}, Test AUC: {result_lda['test_auc']:.4f}, Threshold: {thr_lda:.4f}")
    print(f"LR  - CV: {result_lr['cv_best_roc_auc']:.4f}, Test AUC: {result_lr['test_auc']:.4f}, Threshold: {thr_lr:.4f}")

# Guardar resultados
df_results = pd.DataFrame(all_results)
df_results.to_csv(out_dir / "results.csv", index=False)

print("\nResults saved to", out_dir / "results.csv")