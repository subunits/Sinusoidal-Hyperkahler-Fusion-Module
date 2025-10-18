# Sinusoidal Hyperkähler Fusion Module

This repository introduces a **Sinusoidal Hyperkähler Fusion model**, integrating the **Hyperkähler Convolutional Autoencoder (ConvAE)** and a **Quaternionic Transformer** through **sinusoidal quaternion embeddings**.

---

## 🧩 Overview

The fusion architecture aligns local quaternionic convolutional features with global manifold dynamics while encoding curvature and phase via sinusoidal structure.

---

## ⚙️ Architecture

| Component | Description |
|------------|--------------|
| `SinusoidalQuaternionEmbedding` | Adds phase-based quaternion structure to latent vectors. |
| `HyperkahlerFusion` | Bridges ConvAE encoder and Transformer through quaternionic projection. |
| `fc_project` | Maps sinusoidal quaternion tensor into transformer input space. |

---

## 🧮 Mathematical Core

The sinusoidal embedding modifies each quaternionic component with frequency-scaled trigonometric modulation:

\[
z' = r + \sin(\omega x)i + \sin(\omega y)j + \sin(\omega z)k
\]

This structure captures **periodic curvature** and **rotational symmetries**, essential for representing Hyperkähler manifolds in neural feature spaces.

---

## 🚀 Usage

### 1. Requirements
```bash
pip install torch
```

### 2. Example Run
```bash
python hyperkahler_fusion.py
```
You should see an output tensor confirming successful fusion between modules.

---

## 🔗 Integration Targets

- Plug encoder from `hyperkahler_qcnn.py`
- Plug transformer from previous Hyperkähler manifold model
- Share regularizer and curvature constraints

---

## 🧠 Geometric Insight

| Space | Role | Manifold |
|--------|------|-----------|
| Encoder output | Local symplectic patch | ωᵢ, ωⱼ, ωₖ |
| Sinusoidal embedding | Phase curvature encoding | S¹ ⊂ ℍ |
| Transformer | Global parallel transport | Quaternionic connection |

---

© 2025 — Quaternionic Hyperkähler AI Fusion Prototype
