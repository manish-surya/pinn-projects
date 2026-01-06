# Physics-Informed Machine Learning (PIML) for Ship Stability Prediction

## Overview

This project demonstrates a **Physics-Informed Machine Learning (PIML)** approach for predicting **ship stability**, specifically the **metacentric height (GM)** and **heel angle**, based on ship geometry and loading conditions.

Unlike traditional machine learning models, PIML **incorporates physics constraints directly into the loss function**, ensuring that predictions **adhere to known physical laws** while still learning from data.

This notebook is **Colab-ready**, implemented in Python with PyTorch, and can serve as a **prototype for early-stage ship stability assessment** in naval architecture.

---

## Key Concepts

1. **Ship Stability**:

   - **Metacentric Height (GM)**: A measure of a ship’s initial stability. Larger GM → more stable.
   - **Heel Angle**: Tilt of the ship under a side load; smaller angle → more stable.

2. **Physics-Informed Machine Learning (PIML)**:

   - Combines **data-driven learning** with **physics constraints**.
   - Ensures predictions obey physical principles such as:
     - GM decreases with increasing loading
     - Heel angle increases when GM decreases

3. **Synthetic Dataset**:

   - Generated using simple physics-based formulas to simulate ship behavior:
     - `GM = (B/2)*0.7*(1 - Loading/10000)`
     - `Heel_angle = 5 * (1/(GM+0.1)) + 0.001*Loading`

---

## Dataset

- **Input features (X)**:

  - `L` – Ship length (m)
  - `B` – Beam (width) (m)
  - `T` – Draft (m)
  - `Cb` – Block coefficient (dimensionless)
  - `Loading` – Cargo weight (tons)

- **Target outputs (y)**:

  - `GM` – Metacentric height (m)
  - `Heel_angle` – Heel angle under load (degrees)

- **Normalization**: All features and targets scaled to [0,1] for stable neural network training.

---

## Physics-Informed Constraints

The PIML model incorporates two key physics rules:

1. **GM decreases with increasing loading**:

   - Enforced by computing the gradient of GM w.r.t Loading and penalizing any positive slope.

2. **Heel angle inversely proportional to GM**:

   - Ensures heel angle increases if stability decreases.

The **total loss** is:

\[
\text{Loss} = \text{MSE(data)} + \lambda \times \text{Physics Loss}
\]

where λ = 0.1 (weight for physics constraint).

---

## Neural Network Architecture

- Input layer: 5 neurons (L, B, T, Cb, Loading)
- Hidden layers: 4 layers, 64 neurons each, **Tanh activation**
- Output layer: 2 neurons (GM, Heel angle)
- Optimizer: **Adam**, learning rate = 0.001
- Loss: **MSE + Physics-informed loss**

---

## Performance Metrics

The model is evaluated using standard regression metrics:

| Metric                         | Value  |
| ------------------------------ | ------ |
| MAE (Mean Absolute Error)      | 0.020  |
| RMSE (Root Mean Squared Error) | 0.026  |
| R² Score                       | 0.9998 |

These results show the PIML model **accurately predicts GM and heel angle**, while respecting physical constraints.

---

## Installation

1. Open Google Colab
2. Upload the notebook: `PIML_Ship_Stability.ipynb`
3. Install dependencies:

```bash
pip install torch numpy matplotlib scikit-learn tqdm
```
