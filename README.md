# Open Reality View

Phase 1.5 — **Zero-Training Geometry Feasibility Gate** for online novel-view synthesis from surround-view driving cameras on Windows (RTX 3050 Ti 4GB VRAM).

> The legacy offline 3DGS / OmniRe pipeline is frozen and archived in `open-reality-view-legacy`. This repository depends only on standard Python scientific libraries (NumPy, SciPy, OpenCV, Matplotlib).

## Gate Status

| Gate | Scope | Status |
| :--- | :--- | :--- |
| **Gate A** | Coordinate & Calibration Audit (+ P1 causal ground/timestamp patches & P2 LiDAR overlay) | **Conditional Pass → Patched** |
| **Gate B** | Flat Ground (`B0`) & Ground+Bowl (`B1`) Inverse Projective Mapping Baselines | **Active** |
| **Gate C–E** | Sparse/Dense Reprojection, Causal Temporal Surfel Fusion, Oracle Proxy Mesh | Pending Gate B review |

## Commands (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

pytest -v
python -m src.experiments.gate_a_calib_audit --config configs/experiment.yaml
python -m src.experiments.verify_lidar_overlay --config configs/experiment.yaml
python -m src.experiments.gate_b_ground_projection --config configs/experiment.yaml