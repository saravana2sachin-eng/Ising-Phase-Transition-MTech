import numpy as np
import pandas as pd
import os

L = 20
J = 1.0

def initialize_lattice(L):
    return np.random.choice([-1, 1], size=(L, L))

def monte_carlo_step(lattice, T):
    for _ in range(L * L):
        i = np.random.randint(0, L)
        j = np.random.randint(0, L)

        spin = lattice[i, j]
        neighbors = (
            lattice[(i+1)%L, j] +
            lattice[i, (j+1)%L] +
            lattice[(i-1)%L, j] +
            lattice[i, (j-1)%L]
        )

        delta_E = 2 * J * spin * neighbors

        if delta_E < 0 or np.random.rand() < np.exp(-delta_E / T):
            lattice[i, j] *= -1

    return lattice

def generate_dataset():
    data = []
    labels = []

    temperatures = np.linspace(1.0, 4.0, 30)

    for T in temperatures:
        lattice = initialize_lattice(L)

        for _ in range(200):
            lattice = monte_carlo_step(lattice, T)

        magnetization = abs(np.sum(lattice)) / (L*L)
        label = 1 if T < 2.269 else 0

        data.append([T, magnetization])
        labels.append(label)

    df = pd.DataFrame(data, columns=["Temperature", "Magnetization"])
    df["Label"] = labels

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/ising_mc_data.csv", index=False)

    print("Dataset created successfully!")

if __name__ == "__main__":
    generate_dataset()
