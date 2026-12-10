# Open Reality View

Phase 1.5 — **Zero-Training Geometry Feasibility Gate** for online novel-view synthesis from surround-view driving cameras on Windows (RTX 3050 Ti 4GB VRAM).

## Gate Status

| Gate | Scope | Status |
| :--- | :--- | :--- |
| **Gate A** | Coordinate & Calibration Audit (+ P1 causal patches & P2 LiDAR overlay) | **P1 PASS / P2 Pending Review** |
| **Gate B** | Flat Ground (`B0`) & Ground+Bowl (`B1`) Baselines | **PASS (Frozen Baseline)** |
| **Gate C** | Single-Frame Depth Reprojection (`C1` Sparse LiDAR, `C2a` Metric Depth, `C2b` LiDAR-Aligned) | **Active** |
| **Gate D–E** | Causal Temporal Surfel Fusion, Oracle Proxy Mesh | Pending Gate C review |

## Commands (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu126](https://download.pytorch.org/whl/cu126)
pip install -r requirements.txt

pytest -v
python -m src.experiments.gate_c_reprojection --config configs/experiment.yaml --mode smoke
python -m src.experiments.gate_c_reprojection --config configs/experiment.yaml --mode full
```