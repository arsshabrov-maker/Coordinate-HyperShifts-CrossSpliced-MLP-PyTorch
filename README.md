# ⚡ Coordinate Hyper-Shifts, Cross-Spliced Ensembles & Mega-Hybrid Networks in PyTorch

**Author:** Arsenii Shabrov  
**Framework:** PyTorch, Scikit-Learn, NumPy  
**Previous Repositories:**  
* [Tensor Forge: Visual AI Architecture Sandbox & PyTorch Game](https://github.com)  
* [Backpropagation-Free 2D Geometric Topologies in PyTorch](https://github.com)  
* [Multi-Pass Inner Dialogue & Dynamic Routing in PyTorch](https://github.com)  
* [Non-Monotonic Pit-Step Activations & Autopoietic Morphogenesis in PyTorch](https://github.com)

---

## 📌 Overview

This repository investigates two structural mechanisms and their unified **Mega-Hybrid** combination across **10 diverse tasks** (`3` random seeds: `42, 100, 777`):

1. **Coordinate Hyper-Networks with Directional Geometric Shifts (`Row`, `Col`, `Diag1`, `Diag2`):** A compact generator predicts input-conditioned weight matrices from coordinates $(r, c)$ and input $X$, augmented by directional shifts along rows, columns, and both diagonals (tested individually, jointly, and via sequential freezing).
2. **Cross-Spliced Parallel MLPs (`Splice 2-MLP` & `Splice 3-MLP`):** Parallel networks periodically exchange horizontal slices and diagonal weight quadrants during gradient descent to prevent representational collapse and improve fault tolerance.
3. **Mega-Hybrid (`Splice 3-MLP + Col-Shift + Sym Pit-Steps`):** Combines 3-way horizontal/diagonal weight splicing with dynamic column shifts (`+Col-Shift`) and symmetric non-monotonic pit-step activations (`Symmetric Pit-Steps`).

---

## 📊 Benchmark Results

### Study 1: Mega-Hybrid Step-by-Step Ablation (10 Tasks × 3 Seeds)

| Model Architecture | Overall Mean (10 Tasks) | Double Spiral (`01`) | Digits `8×8` (`05`) | Future Chaos `+5` (`06`) | Parity Logic (`07`) | OOD Scale `×2.5` (`08`) | `30%` Sensor Fault (`09`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4. MEGA-HYBRID (`Splice 3-MLP + Col-Shift + PitSteps`)** | **`84.41%`** | **`100.00%`** | `97.85%` | **`59.13%`** | **`64.33%`** | `93.33%` | `91.41%` |
| **2. `MLP + Col-Shift + Sym Pit-Steps`** | `83.97%` | **`100.00%`** | **`98.00%`** | `58.52%` | `63.00%` | **`95.50%`** | `86.96%` |
| **1. `MLP + Col-Shift (GELU)`** | `83.65%` | `99.78%` | `96.52%` | `57.77%` | `62.50%` | `92.33%` | `90.52%` |
| **0. `Standard MLP (GELU Baseline)`** | `83.53%` | `99.56%` | `97.26%` | `57.16%` | `61.67%` | `92.50%` | `90.89%` |
| **3. `Splice 3-MLP (GELU)`** | `83.34%` | `95.56%` | `97.19%` | `58.37%` | `60.50%` | `92.67%` | **`92.00%`** |

### Study 2: Directional Hyper-Shift Ablation (`Builder Only` vs. `Row / Col / Diag1 / Diag2`)

| Hyper-Network Variant | Overall Mean (10 Tasks) | Digits `8×8` (`05`) | `30%` Sensor Fault (`09`) | Key Finding |
| :--- | :---: | :---: | :---: | :--- |
| **`0. Standard MLP (Reference)`** | `83.53%` | `97.26%` | `90.89%` | Dense baseline |
| **`3. Builder + Col-Shift`** | **`80.07%`** | **`96.07%`** | **`87.85%`** | **Strongest single shift (`+14.22%` over Base Builder on Digits)** |
| **`6. Builder + All 4 Shifts (Unfrozen)`** | `79.90%` | `95.48%` | `86.74%` | Joint directional modulation |
| **`4. Builder + Diag1-Shift`** | `76.79%` | `84.30%` | `70.81%` | Moderate diagonal gain |
| **`2. Builder + Row-Shift`** | `76.77%` | `80.52%` | `68.00%` | Helps parity logic (`62.83%`) |
| **`1. Base Builder Only (X, Row, Col)`** | `76.10%` | `81.85%` | `68.52%` | Unshifted coordinate hyper-net |
| **`5. Builder + Diag2-Shift`** | `75.25%` | `79.48%` | `65.11%` | Anti-diagonal shift |

---

## 🚀 Quick Start

```bash
git clone https://github.com
cd Coordinate-HyperShifts-CrossSpliced-MLP-PyTorch
pip install torch scikit-learn numpy
python mega_hybrid_benchmark.py
```
