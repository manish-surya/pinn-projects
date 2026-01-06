# Generative Ship Hull Design with Physics-Informed Neural Networks (PINNs)

## Overview

This project demonstrates a **physics-informed generative model** for creating **novel ship hull designs**. The goal is to generate hull shapes that satisfy **hydrodynamic and stability constraints**, leveraging a **Variational Autoencoder (VAE)** guided by **Physics-Informed Neural Networks (PINNs)**.

Traditional generative models may produce hulls that look plausible but **violate fundamental physics**. By including physics-based constraints in the training loss, this model ensures that generated designs are **feasible for real-world ship design**.

---

## Key Concepts

1. **Generative Modeling for Ship Design**

   - Uses a **Variational Autoencoder (VAE)** to map a low-dimensional latent vector to ship hull parameters.
   - Enables exploration of the **design space** and generation of new hull concepts.

2. **Physics-Informed Neural Networks (PINNs)**

   - Enforces **physical constraints** during training:
     - Resistance must be positive
     - Stability (GM) must exceed a minimum threshold
   - Combines **data-driven learning** with **physics rules**, improving reliability and design feasibility.

3. **Hull Parameters (Features)**

   - `L` – Ship length (m)
   - `B` – Beam (width) (m)
   - `T` – Draft (depth) (m)
   - `Cb` – Block coefficient (dimensionless)

4. **Target Physics Outputs (Surrogate Metrics)**

   - **Resistance (R)** – simplified hydrodynamic resistance (kN)
   - **Metacentric height (GM)** – stability metric (m)

---

## Dataset

- **Synthetic dataset** of 500 hulls
- Generated using simplified physics formulas:

\[
R = 0.5 \cdot \rho \cdot g \cdot T \cdot B \cdot L^{2/3} \cdot Cb^2
\]

\[
GM = \frac{B}{2} \cdot 0.7 \cdot (1 - \frac{Cb}{1.2})
\]

- Features and targets are **normalized** for neural network training.

---

## Physics-Informed Constraints

The generative model ensures that:

1. **Resistance must be positive**

   - Prevents physically impossible hulls (negative drag).

2. **Stability (GM) ≥ 2 m**

   - Ensures generated hulls are initially stable.

The **total loss** during training combines:

\[
\text{Loss} = \text{Reconstruction Loss} + \lambda_1 \cdot \text{KL Divergence} + \lambda_2 \cdot \text{Physics Loss}
\]

- `Reconstruction Loss`: ensures the VAE can reproduce original hulls
- `KL Divergence`: regularizes latent space
- `Physics Loss`: enforces resistance and stability constraints
- Weights: λ1 = 0.001, λ2 = 0.1

---

## Neural Network Architecture

**Variational Autoencoder (VAE)**:

- **Encoder**: Input → Hidden (64 neurons, Tanh) → Latent space (2D)
- **Decoder**: Latent vector → Hidden (64 neurons, Tanh) → Output (4 hull parameters)
- Output layer uses **Sigmoid** activation for normalized features

---

## Training

- **Optimizer**: Adam, learning rate = 0.001
- **Epochs**: 2000
- **Loss Components**:

  - MSE reconstruction loss
  - KL divergence
  - Physics-informed loss

- Training results show **loss convergence** while respecting physics constraints.

---

## Generating New Hull Designs

Once trained, the VAE can **generate novel hulls** by sampling latent vectors.

- Example outputs include:
  Hull 1: L=145.2, B=22.3, T=10.1, Cb=0.723, R=312.5 kN, GM=5.1 m
  Hull 2: L=180.4, B=25.1, T=12.0, Cb=0.651, R=410.2 kN, GM=5.6 m
- All generated hulls **satisfy physics constraints** (positive resistance, GM ≥ 2 m).

---

## Installation

1. Open Google Colab
2. Upload the notebook: `Generative_Hull_PINN.ipynb`
3. Install dependencies:

```bash
pip install torch numpy matplotlib scikit-learn tqdm
```
