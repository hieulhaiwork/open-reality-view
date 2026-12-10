# Open Reality View

Phase 1.5 — **Zero-Training Geometry Feasibility Gate** for online novel-view synthesis from surround-view driving cameras on resource-constrained hardware (Windows, RTX 3050 Ti 4GB VRAM).

> **Note:** The previous offline 3DGS / OmniRe / DriveStudio exploration has been frozen and archived in `open-reality-view-legacy` for scientific baseline comparison. This repository has zero dependency on OmniRe, DriveStudio, or custom CUDA extensions.

## Current Gate Status

| Gate | Scope | Status |
| :--- | :--- | :--- |
| **Gate A** | Coordinate & Calibration Audit (raw nuScenes JSON + LiDAR ground plane + chase-cam poses) | **Active** |
| **Gate B** | Ground / Bowl Projection Baseline | Pending Gate A review |
| **Gate C** | Single-frame Reprojection (Sparse LiDAR vs. Dense Depth) | Pending Gate B |
| **Gate D** | Causal Temporal Surfel Fusion | Pending Gate C |
| **Gate E** | Oracle Proxy Mesh Injection | Pending Gate D |

## Quick Start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

pytest -v
python -m src.experiments.gate_a_calib_audit --config configs/experiment.yaml
```

