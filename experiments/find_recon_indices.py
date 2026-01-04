import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Y_PATH = os.path.join(BASE_DIR, "feature_engineering", "base_features", "y_unsw.npy")

print(f"Loading labels from {Y_PATH}...")
y = np.load(Y_PATH, allow_pickle=True)

print(f"Unique classes: {np.unique(y)}")

# Find indices where label is RECON
recon_indices = np.where(y == "RECON")[0]

if len(recon_indices) == 0:
    print("No RECON samples found!")
else:
    print(f"Found {len(recon_indices)} RECON samples.")
    
    # search for a transition BENIGN -> RECON -> RECON ...
    # We look for a block of 5 RECON preceded by 10 BENIGN
    
    found_transition = False
    for idx in recon_indices:
        if idx > 20 and idx + 5 < len(y):
            # Check previous 10 samples are BENIGN
            prev_labels = y[idx-10:idx]
            # Check next 5 samples are RECON
            next_labels = y[idx:idx+5]
            
            if np.all(prev_labels == "BENIGN") and np.all(next_labels == "RECON"):
                print(f"[FOUND] Stable Transition BENIGN -> RECON (x5) at index: {idx}")
                print(f"Context: {y[idx-5:idx+10]}")
                found_transition = True
                break
    
    if not found_transition:
        print("Could not find a clean BENIGN -> RECON transition (10 benign steps before).")
        print(f"First 10 RECON indices: {recon_indices[:10]}")
