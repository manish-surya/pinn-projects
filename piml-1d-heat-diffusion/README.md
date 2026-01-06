# 1D Heat Equation Prediction using Physics-Informed Machine Learning (PIML)

## Overview

This project demonstrates a **Physics-Informed Machine Learning (PIML)** approach to solving the **1D heat equation**:

\[
\frac{\partial u}{\partial t} = \alpha \frac{\partial^2 u}{\partial x^2}, \quad x \in [0, L], \, t \in [0, T]
\]

- **Goal:** Predict the temperature distribution \(u(x,t)\) along a rod over time using a neural network, **while enforcing the heat equation as a physics constraint**.
- **Why PIML?**
  Traditional neural networks trained only on data may violate physics laws. PIML **combines data-driven learning with physical laws** for more accurate and reliable predictions.

---

## Key Concepts

1. **Physics-Informed Loss**

   - The model is trained with a combined loss:
     \[
     \text{Loss} = \text{MSE(data)} + \lambda \cdot \text{Physics Loss}
     \]
   - **MSE(data):** Mean Squared Error between predicted and analytical temperatures
   - **Physics Loss:** PDE residual \(f = u*t - \alpha u*{xx}\), minimized using **automatic differentiation**

2. **Forward Problem**

   - Given initial and boundary conditions, predict \(u(x,t)\) for all times and positions along the rod.

3. **Neural Network Architecture**

   - Input: 2 features \([x, t]\)
   - Hidden layers: 2 layers, 64 neurons, **tanh activation**
   - Output: 1 value (temperature \(u(x,t)\))

---

## Dataset

- Generated synthetically using **analytical solution**:
  \[
  u(x,t) = \sin(\pi x) \, e^{-\pi^2 \alpha t}, \quad \alpha = 0.01
  \]
- Spatial domain: \(x \in [0,1]\), 50 points
- Temporal domain: \(t \in [0,1]\), 50 points
- Total samples: 2500 points (flattened for training)

---

## Physics-Informed Neural Network (PIML)

1. **Data Loss:** MSE between predicted \(u(x,t)\) and analytical solution.
2. **Physics Loss:** Enforces the 1D heat equation using **automatic differentiation** in PyTorch:

   - Compute \(\frac{\partial u}{\partial t}\) and \(\frac{\partial^2 u}{\partial x^2}\)
   - Residual: \(f = u*t - \alpha u*{xx}\)
   - Physics loss = MSE(f)

3. **Total Loss:** Combines **data loss** + **0.1 × physics loss**

---

## Training Details

- Optimizer: **Adam**, learning rate = 0.001
- Epochs: 2000
- Device: GPU (if available)

**Training shows** convergence of total loss while satisfying both data and physics constraints.

---

## Evaluation Metrics

| Metric                         | Value  |
| ------------------------------ | ------ |
| MAE (Mean Absolute Error)      | 0.0075 |
| RMSE (Root Mean Squared Error) | 0.0090 |
| R² Score                       | 0.9999 |

- Predictions are highly accurate and **respect the physics of the heat equation**.

---

## Visualization

- Predicted vs analytical solution at final time \(t = 1.0\):

![Temperature Plot](temperature_plot.png) _(generated using matplotlib)_

- Neural network captures **temperature decay** along the rod accurately.

---

## Installation

1. Open Google Colab
2. Upload notebook: `PIML_1D_Heat.ipynb`
3. Install dependencies:

```bash
pip install torch numpy matplotlib tqdm scikit-learn
```
