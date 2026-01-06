# Physics-Informed Neural Network (PINN) for Ship Hull Resistance

## Overview

This project demonstrates a **Physics-Informed Neural Network (PINN)** for predicting **hydrodynamic resistance of ship hulls** based on their geometric parameters.

Unlike traditional machine learning models that rely purely on data, a **PINN incorporates physics laws** directly into the loss function. This ensures that the predictions **respect known physical behavior**—for example, that resistance increases with displacement.

The model is implemented in **Python using PyTorch** and is **Colab-ready**. It can serve as a **prototype for early-stage ship design evaluation**, helping designers quickly assess hull resistance without running computationally expensive CFD simulations.

---

## Key Concepts

1. **Ship Hull Resistance**:Resistance is the force opposing the motion of a ship through water. It depends on hull dimensions, shape, and operating conditions. Reducing resistance improves fuel efficiency and performance.
2. **Physics-Informed Neural Networks (PINNs)**:PINNs combine **neural networks** with **physical constraints** (e.g., laws of fluid dynamics). The network learns from data while being guided by physics equations, improving **data efficiency and reliability**.
3. **Surrogate Modeling**:
   A surrogate model is a **fast approximation** of a complex simulation or experiment. Here, the PINN acts as a surrogate for **CFD-based resistance prediction**.

---

## Dataset

Since we are creating a **demonstration project**, the dataset is **synthetic**:

- **Features (inputs)**:

  - `L` – Ship length (m)
  - `B` – Beam (width) (m)
  - `T` – Draft (depth) (m)
  - `Cb` – Block coefficient (dimensionless, describes hull fullness)

- **Target (output)**:

  - `R` – Resistance (kN), calculated using a simplified naval architecture formula:

  \[
  R = 0.5 \times \rho \times g \times T \times B \times L^{2/3} \times Cb^2
  \]

  This is a **toy formula** for demonstration purposes. In practice, CFD or towing tank data would be used.

- **Normalization**: All inputs and outputs are scaled to [0,1] for stable neural network training.

---

## Physics Constraint

The PINN includes a **physics-informed loss function** based on **displacement volume**:

\[
V = L \times B \times T \times Cb
\]

We know physically that **resistance should increase as displacement increases**. We encode this into the network by **penalizing predictions where resistance decreases with increasing volume**.

The final loss is a weighted combination of:

\[
\text{Loss} = \text{MSE(data)} + \lambda \times \text{Physics Loss}
\]

where λ = 0.1 (weight for physics constraint).

---

## Neural Network Architecture

- Input layer: 4 neurons (L, B, T, Cb)
- 4 hidden layers, 64 neurons each, **Tanh activation**
- Output layer: 1 neuron (R)
- Optimizer: **Adam**, learning rate = 0.001
- Loss: **MSE + Physics-informed loss**

---

## Accuracy Metrics

To evaluate model performance, we use standard regression metrics:

- **Mean Absolute Error (MAE)**: Average error magnitude
- **Root Mean Squared Error (RMSE)**: Penalizes larger errors
- **R² Score**: Explains variance captured by the model

Example outputs (synthetic data):
MAE: 1.23 kN
RMSE: 1.56 kN
R²: 0.998

These metrics show that the **PINN can learn the trend accurately** and respect physical constraints.

---

## Installation

1. Open Google Colab
2. Clone or upload the notebook: `PINN_Hull_Resistance.ipynb`
3. Install dependencies:

```bash
pip install torch numpy matplotlib scikit-learn tqdm
```
