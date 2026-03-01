"""
M.Tech Project: Phase Transition Detection in 2D Ising Model

This script performs scientific analysis of the Monte Carlo generated dataset.
It visualizes the relationship between Temperature and Magnetization
to observe the phase transition near the critical temperature (Tc ≈ 2.269).
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Step 1: Identify Project Root Directory
# ------------------------------------------------------------
# __file__ gives current file path (analysis.py)
# We move two levels up to reach the main project folder.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ------------------------------------------------------------
# Step 2: Construct Correct Dataset Path
# ------------------------------------------------------------
data_path = os.path.join(BASE_DIR, "data", "ising_mc_data.csv")

# ------------------------------------------------------------
# Step 3: Load Monte Carlo Simulation Dataset
# ------------------------------------------------------------
# The dataset contains:
# Temperature
# Magnetization
# Label (Ordered = 1, Disordered = 0)
df = pd.read_csv(data_path)

# ------------------------------------------------------------
# Step 4: Create Results Directory (if not exists)
# ------------------------------------------------------------
results_dir = os.path.join(BASE_DIR, "results")
os.makedirs(results_dir, exist_ok=True)

# ------------------------------------------------------------
# Step 5: Plot Phase Transition Curve
# ------------------------------------------------------------
# In statistical physics:
# At low temperature → magnetization high (ordered phase)
# At high temperature → magnetization drops (disordered phase)
# Around Tc ≈ 2.269 → sudden transition occurs

plt.figure()
plt.scatter(df["Temperature"], df["Magnetization"])
plt.xlabel("Temperature")
plt.ylabel("Magnetization")
plt.title("Phase Transition in 2D Ising Model")

# ------------------------------------------------------------
# Step 6: Save Graph to Results Folder
# ------------------------------------------------------------
plot_path = os.path.join(results_dir, "phase_transition.png")
plt.savefig(plot_path)

print("Phase transition graph saved in results folder!")
