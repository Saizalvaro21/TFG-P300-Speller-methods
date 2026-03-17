#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Demo: comparing plaintext inference vs Homomorphic Encryption (Paillier)
- Load a pre-trained pipeline (LDA)
- Take K samples from test_features.npz
- Measure plaintext prediction time
- Encrypt vectors (Paillier) and perform the equivalent linear prediction in the encrypted domain:
    y = w·x + b  (using only the linear part of LDA)
- Decrypt scores & compare with plaintext (error ~0)
- Print time / sample for HE

Requirements:
- The following artifacts must already exist (example: time-window baseline):
    featuresdir = inputs/SE001_timewin64
    modeldir    = runs/timewin64_cv
  or using xDAWN:
    featuresdir = inputs/SE001_xdawn
    modeldir    = runs/xdawn_cv

- Library: python-paillier (phe). If missing: pip install "phe==1.5.0"
"""

import argparse
import time
import numpy as np
from pathlib import Path
import joblib

try:
    import phe as paillier
except Exception as e:
    paillier = None

def load_data_and_model(featuresdir: Path, modeldir: Path):
    te = np.load(featuresdir/"test_features.npz")
    Xte, yte = te["X"], te["y"]
    pipe = joblib.load(modeldir/"model_best.joblib")
    # Extract scaler and LDA from the Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    scaler = None; lda = None
    try:
        # pipe = Pipeline([('scaler', ...), ('clf', ...)])
        scaler = pipe.named_steps.get("scaler", None)
        lda = pipe.named_steps.get("clf", None)
    except Exception:
        pass
    if scaler is None or lda is None:
        raise RuntimeError("Scaler/clf not found in the Pipeline. This script only supports Pipeline(['scaler','clf']).")
    if not isinstance(lda, LinearDiscriminantAnalysis):
        raise RuntimeError("This HE demo only supports linear LDA.")
    return Xte, yte, pipe, scaler, lda

def lda_linear_form(lda, X_std):
    """
    Returns the linear score g(x) ≈ w·x + b to compare plaintext vs HE.
    For binary LDA, decision_function is equivalent to a linear form in normalized space.
    Here we take coef_ and intercept_ from the fitted 'clf' in the Pipeline.
    """
    # sklearn LDA has attributes coef_, intercept_ when solver='svd' + predict_proba
    w = lda.coef_.reshape(-1)
    b = float(lda.intercept_.reshape(-1)[0])
    scores = X_std @ w + b
    return scores, w, b

def he_linear_scores(X_std, w, b, keybits=2048):
    """
    Compute y = w·x + b using Paillier HE.
    HE supports addition & multiplication by plaintext numbers:
    Enc(sum_i w_i * x_i) = sum_i (Enc(x_i) * w_i)
    Convention: encrypt x (data), keep w,b in plaintext (server side).
    """
    if paillier is None:
        raise RuntimeError("Missing 'phe' library. Install: pip install 'phe==1.5.0'")

    pub, priv = paillier.generate_paillier_keypair(n_length=keybits)

    he_times = []
    scores_dec = []

    for i in range(X_std.shape[0]):
        x = X_std[i]
        t0 = time.perf_counter()
        # encrypt each feature
        enc_x = [pub.encrypt(float(v)) for v in x]
        # w·x (w is plaintext): sum_i (enc_x_i * w_i)
        enc_dot = None
        for xi_enc, wi in zip(enc_x, w):
            term = xi_enc * float(wi)
            enc_dot = term if enc_dot is None else enc_dot + term
        # + b
        enc_score = enc_dot + float(b)
        # decrypt
        score = priv.decrypt(enc_score)
        t1 = time.perf_counter()
        he_times.append(t1 - t0)
        scores_dec.append(score)
    return np.asarray(scores_dec), np.mean(he_times), np.std(he_times)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--featuresdir", type=str, default="inputs/SE001_timewin64",
                    help="Directory containing test_features.npz")
    ap.add_argument("--modeldir", type=str, default="runs/timewin64_cv",
                    help="Directory containing model_best.joblib")
    ap.add_argument("--K", type=int, default=8, help="Number of test samples for the demo")
    ap.add_argument("--keybits", type=int, default=2048, help="Paillier key length")
    args = ap.parse_args()

    featuresdir = Path(args.featuresdir); modeldir = Path(args.modeldir)
    Xte, yte, pipe, scaler, lda = load_data_and_model(featuresdir, modeldir)

    # Take the first K samples for a fast demo
    K = min(args.K, len(Xte))
    X = Xte[:K].copy(); y = yte[:K].copy()

    # Plaintext: use pipeline predict_proba
    t0 = time.perf_counter()
    proba_plain = pipe.predict_proba(X)[:,1]
    t1 = time.perf_counter()
    plain_time = (t1 - t0)/K if K > 0 else 0.0

    # Get normalized feature vectors and linear LDA coefficients
    X_std = scaler.transform(X)
    scores_pt, w, b = lda_linear_form(lda, X_std)

    # HE linear: y = w·x + b in the encrypted domain
    scores_he, he_mean, he_std = he_linear_scores(X_std, w, b, keybits=args.keybits)

    # Normalize to be “similar” to decision_function
    # (predict_proba applies sigmoid/softmax after the linear stage;
    #  here we illustrate only the linear level)
    # Check difference
    mae = float(np.mean(np.abs(scores_pt - scores_he)))

    print(f"[DEMO] featuresdir={featuresdir}  modeldir={modeldir}  K={K}  keybits={args.keybits}")
    print(f"[PLAINTEXT] time/sample ≈ {plain_time:.6f} s (pipeline predict_proba)")
    print(f"[HE-LINEAR] time/sample ≈ {he_mean:.6f} ± {he_std:.6f} s")
    print(f"[CHECK] |scores_plain - scores_HE| MAE = {mae:.6e}")

    # Short concluding hint
    if mae < 1e-6:
        print("[OK] Linear scores match almost exactly between plaintext and HE (error ~0).")
    else:
        print("[WARN] Small discrepancy between plaintext and HE, usually negligible due to numerical error.")

if __name__ == "__main__":
    main()
