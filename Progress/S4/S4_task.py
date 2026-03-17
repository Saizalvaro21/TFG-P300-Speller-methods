import os
import glob
import json
import argparse
from pathlib import Path
import numpy as np
import mne



in_64 = Path("./inputs/SE001_timewin64")
in_xdawn = Path("./inputs/SE001_xdawn")


subjects = [f"A_{str(i).zfill(2)}" for i in range(1, 20)]  # A_01 to A_19

for subject in subjects:
    if not (in_64 / f"{subject}_train_features.npz").exists():
        print(f"File {f"{subject}_train_features.npz"} not found, skipping {subject}.")
        continue
    train64 = np.load(in_64 / f"{subject}_train_features.npz")
    test64 = np.load(in_64 / f"{subject}_test_features.npz")
    train_xdawn = np.load(in_xdawn / f"{subject}_train_features.npz")
    test_xdawn = np.load(in_xdawn / f"{subject}_test_features.npz")

    print(f"{subject}")
    print(25 * "=" + " Train 64 " + 25 * "=")
    print(f"size:   [{np.size(train64['X'])},{np.size(train64['y'])} ]")
    print(f"X:\n -- {train64['X'].shape}\n ")
    print(f"y:\n { train64['y'].shape} \n")
    print(25 * "=" + " Test  64 " + 25 * "=")
    print(f"size:   [{np.size(test64['X'])},{np.size(test64['y'])} ]")
    print(f"X:\n { test64['X'].shape}")
    print(f"y:\n {test64['y'].shape}")
    print(25 * "=" + " Train xD " + 25 * "=")
    print(f"size:   [{np.size(train_xdawn['X'])},{np.size(train_xdawn['y'])} ]")
    print(f"X:n { train_xdawn['X'].shape}")
    print(f"y:n {train_xdawn['y'].shape}")
    print(25 * "=" + " Test xD " + 25 * "=")
    print(f"size:   [{np.size(test_xdawn['X'])},{np.size(test_xdawn['y'])} ]")
    print(f"X: { test_xdawn['X'].shape}")
    print(f"y: {test_xdawn['y'].shape}")
    print(4*"\n")

    input("Press anything to continue...")





