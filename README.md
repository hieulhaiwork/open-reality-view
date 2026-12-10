# Open Reality View

![Status: Discontinued](https://img.shields.io/badge/status-discontinued-lightgrey)
![Type: Research prototype](https://img.shields.io/badge/type-research%20prototype-blue)
![Training: None](https://img.shields.io/badge/new%20training-none-green)

> **Project closed — feasibility study.** Active development has been discontinued. This repository is retained as a record of the experiments, implementation, and lessons learned. The original objective of real-time, photorealistic novel-view synthesis was not achieved.

## Overview

Open Reality View (ORV) was an independent research project investigating whether a Tesla Reality View-inspired third-person driving visualization could be generated online from surround-view cameras on consumer-grade hardware.

The objective was not simply to render a conventional 360° surround-view image, but to reconstruct a visually convincing and geometrically consistent view of an unfamiliar, dynamic driving environment without per-scene optimization or a large generative model at runtime.

An earlier exploration of offline 4D Gaussian Splatting (OmniRe) and diffusion-based refinement was frozen because real-time rendering of a pre-reconstructed scene does not establish online reconstruction feasibility. This repository investigated a lighter, geometry-guided alternative.

## Research hypothesis

Pretrained metric depth estimation, geometric reprojection, and bounded causal temporal memory may provide a sufficiently accurate foundation for resource-efficient novel-view synthesis.

The study tested whether previously observed surfaces could be recovered from historical camera frames without relying on generative inpainting, while preserving current observations and maintaining geometric consistency.

```mermaid
flowchart TD
    A[Surround-view RGB cameras] --> B[Pretrained metric depth]
    B --> C[3D unprojection and reprojection]
    D[Calibration and dataset ego pose] --> C
    C --> E[Current-frame geometry]
    E --> F[Bounded temporal surfel cache]
    F --> G[Historical visibility and conflict rejection]
    E --> H[Current-priority fusion and rasterization]
    G --> H
    H --> I[Novel-view RGB, depth and provenance]
    J[LiDAR-based ground estimate] --> H
```

The diagram represents the experimental pipeline, not a validated production architecture.

## Experimental setup

| Item | Configuration |
| --- | --- |
| Hardware | NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4 GB VRAM |
| Operating system | Windows |
| Dataset | nuScenes v1.0-mini |
| Scenes | `scene-0061`, `scene-0103`, `scene-0655` |
| Camera configurations | Six surround-view cameras or three forward-facing cameras (FOLLOW mode) |
| Virtual camera | 2.6 m above estimated ground, 4 m behind ego, 75° horizontal FOV |
| Output resolution | 1024 × 576 |
| Main depth models | Depth Anything V2 Metric Outdoor Small, Metric3D V2 ViT-Small, UniDepth V2 ViT-Small |
| Final temporal windows | K0, K5, K10 (previous keyframes) |
| New neural network training | None |
| Cloud compute cost for the geometry feasibility phase | $0 |

The experiments used dataset-provided ego poses and LiDAR-derived ground estimates as privileged inputs. They therefore do **not** establish a fully camera-only deployment pipeline. nuScenes keyframe evaluation runs at approximately 2 Hz; renderer FPS, depth inference throughput, and world-update rate are distinct quantities.

## Experimental progression

| Gate | Experiment | Outcome |
| --- | --- | --- |
| A | Coordinate conventions, sensor calibration and virtual camera audit | Core transformations validated; causal processing added |
| B | Flat-ground and 3D bowl texture projection | Functional baseline; geometric distortion remained |
| C | Single-frame depth reprojection and LiDAR-aligned diagnostic | Novel-view reconstruction demonstrated; raw metric depth scale was unreliable |
| C.5 | Pretrained metric depth benchmark | Metric depth accuracy improved substantially |
| C5 Runtime | Resolution, fixed-scale calibration and camera-count ablations | Depth-module throughput targets reached by a lightweight candidate |
| D0 | Bounded causal temporal surfel fusion | Texture coverage improved; geometric consistency remained scene-dependent |
| D1-A | Joint quality validation (three-scene smoke evaluation) | No candidate met all locked quality criteria |
| D1-B | GPU-native end-to-end optimization | Not pursued |
| E | Dynamic proxy mesh | Not pursued |

## Key findings

### 1. Fast metric depth was feasible at the module level

A low-resolution Depth Anything V2 model with fixed per-camera scale coefficients achieved the preliminary depth accuracy and latency targets. The coefficients were fitted on `scene-0061` and reused without same-frame LiDAR correction.

Runtime ablation results on `scene-0103`:

| Configuration | AbsRel ↓ | δ1 ↑ | Median latency ↓ | Depth throughput ↑ |
| --- | ---: | ---: | ---: | ---: |
| DA V2 fixed scale, 6 cameras | 15.45% | 77.42% | 82.56 ms | 12.11 Hz |
| DA V2 fixed scale, 3 forward cameras | 14.95% | 77.11% | 44.93 ms | 22.26 Hz |
| UniDepth V2 res0, 3 forward cameras | 6.86% | 95.03% | 142.33 ms | 7.03 Hz |
| UniDepth V2 default, 6 cameras | 7.73% | 94.75% | 577.03 ms | 1.73 Hz |

These timings describe the depth stage, not the full reconstruction pipeline. The benchmark used two warm-up frames and 15 timed frames; it does not establish long-duration real-time performance.

### 2. Temporal memory improved texture coverage

The final smoke evaluation demonstrated that historical observations could fill a substantial portion of the missing image regions, even when using the fast three-camera configuration.

**DA V2 fixed scale, three forward cameras, equal-footprint rendering:**

| Scene | K0 coverage | K10 coverage | Coverage gain | Ground-consistent recovery | Mean depth conflict |
| --- | ---: | ---: | ---: | ---: | ---: |
| `scene-0061` | 66.4% | 86.3% | +19.9 pp | 38.2% | 16.48% |
| `scene-0103` | 70.1% | 85.5% | +15.4 pp | 37.0% | 3.76% |
| `scene-0655` | 72.8% | 83.9% | +11.0 pp | 36.3% | 3.18% |

Coverage describes pixels filled by the renderer, including splat footprints. It must not be interpreted as the percentage of the physical environment reconstructed correctly.

### 3. Geometric consistency remained the limiting factor

D1-A tested four depth/camera configurations across three scenes and two nonzero history windows, giving 24 temporal configurations. Four keyframes were rendered per candidate and scene; the paired temporal summary used the three non-initial keyframes. The underlying history was processed causally.

The quality thresholds were fixed before evaluation:

| Locked criterion | Smoke result |
| --- | ---: |
| Common-anchor AbsRel ≤ 20% and δ1 ≥ 75% | 12/12 candidate–scene combinations passed |
| Equal-footprint coverage gain ≥ 10 percentage points | 20/24 passed |
| Mean target depth conflict ≤ 5% | 16/24 passed |
| Pixel-weighted, surface-supported, ground-consistent near-field recovery ≥ 50% | **0/24 passed** |
| All numerical quality criteria together | **0/24 passed** |

At K10, ground-consistent recovery and mean target depth conflict were:

| Candidate | 0061 recovery | 0103 recovery | 0655 recovery | 0061 conflict | 0103 conflict | 0655 conflict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DA V2 fixed scale, 6cam | 31.7% | 35.4% | 35.6% | 10.11% | 3.24% | 3.16% |
| DA V2 fixed scale, 3cam | 38.2% | 37.0% | 36.3% | 16.48% | 3.76% | 3.18% |
| UniDepth default, 6cam | 38.5% | 44.4% | 37.2% | 13.04% | 2.79% | 1.50% |
| UniDepth res0, 3cam | 38.5% | 44.3% | 33.4% | 15.60% | 2.84% | 2.08% |

The more accurate UniDepth controls did not resolve the recovery problem. Visual results also retained holes, fragmented surfaces and distorted object boundaries.

## Why the project was discontinued

The experimental evidence supports the feasibility of individual components but not the original system-level objective.

The main issue was not simply the speed of neural inference. Independent monocular depth predictions and the tested temporal fusion method did not produce sufficiently consistent geometry across observations. Increasing history length could improve texture coverage while increasing depth conflicts or recovering incompatible surfaces.

Further work would likely require substantially more sophisticated multi-view geometry, temporal depth estimation, motion modeling, surface fusion and GPU optimization. That would exceed the intended scope of this lightweight, low-cost research project.

Rather than continue adding components or lower the original success criteria, active development was stopped.

**This is a resource-allocation decision based on the available evidence, not a proof that real-time photorealistic novel-view synthesis is impossible.** The latest available joint validation is a smoke evaluation; a full-sequence D1-A result and a D1-B end-to-end GPU benchmark are not available. No claim of a formal full-sequence failure or achieved Tesla-equivalent performance is made.

## Scientific controls and limitations

- Fixed-scale calibration used only `scene-0061`; the coefficients were frozen for D1-A.
- `scene-0103` was used in earlier model comparisons; `scene-0655` was added as a new evaluation scene.
- Historical sensor observations were selected causally. No future sensor observations or current-frame overwrite violations were reported in the final smoke artifacts.
- Ego pixels were excluded from environmental coverage metrics.
- Equal-footprint ablation separated temporal recovery from coverage gained through enlarged surfel footprints.
- Surface-supported eligibility uses predicted historical depth. Ground-consistent recovery depends on the estimated road plane and is not independent dense ground truth.
- LiDAR evaluation is sparse; nuScenes does not provide a physical chase-camera RGB reference.
- Ground-estimate staleness reached 6.051 s on `scene-0061`, a possible contributor to the observed failures.
- Depth caches were used for quality evaluation only, not as evidence of online inference performance.

## Repository structure

```text
open-reality-view/
├── configs/
│   └── experiment.yaml
├── src/
│   ├── datasets/       # nuScenes loader and sensor provenance
│   ├── geometry/       # SE(3), ground estimation, depth and temporal cache
│   ├── models/         # Pretrained depth model wrappers
│   ├── rendering/      # Bowl and point-based rasterizers
│   └── experiments/    # Gate A through D1-A
├── tests/              # Geometry and evaluation regression tests
├── requirements.txt
└── README.md
```

## Reproducing the experiments

The commands below are retained for research reproducibility, not as instructions for a supported product.

Prepare a Python environment with CUDA-enabled PyTorch appropriate for the local driver and install the remaining dependencies. The original Windows setup used CUDA 12.6 wheels.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pytest -q
```

Download [nuScenes v1.0-mini](https://www.nuscenes.org/nuscenes) separately and configure `dataset.dataroot` in `configs/experiment.yaml` (default: `data/nuscenes/raw`).

Representative experiment entry points:

```powershell
python -m src.experiments.gate_a_calib_audit --config configs/experiment.yaml
python -m src.experiments.gate_c_reprojection --config configs/experiment.yaml --mode smoke
python -m src.experiments.gate_d1a_joint_validation --config configs/experiment.yaml --mode smoke --out_dir outputs/gate_d1a_smoke
```

D1-A requires the frozen fixed-scale artifact at `outputs/gate_c5_runtime/sustained_runtime_details.json`, or its configured equivalent. Preserve the original artifact to reproduce the evaluated configuration; do not refit scales on the evaluation scenes.

The repository ignores local datasets, outputs, and model weights. Reproduction therefore also requires the original experiment artifacts or their regeneration. Upstream dependencies and pretrained model downloads may change over time.

## Research artifacts

All experimental artifacts are preserved in the
[Final Research Archive](https://github.com/hieulhaiwork/open-reality-view/releases/tag/v0.1.0-final).

| Artifact | Contents |
| :--- | :--- |
| [gate_b.zip](../../releases/download/v0.1.0-final/gate_b.zip) | Flat-ground and bowl baselines |
| [gate_c.zip](../../releases/download/v0.1.0-final/gate_c.zip) | Single-frame reprojection results |
| [gate_c5.zip](../../releases/download/v0.1.0-final/gate_c5.zip) | Metric depth model comparison |
| [gate_c5_runtime.zip](../../releases/download/v0.1.0-final/gate_c5_runtime.zip) | Depth accuracy, latency ablations, and frozen scales |
| [gate_d0.zip](../../releases/download/v0.1.0-final/gate_d0.zip) | Causal temporal fusion pilot |
| [gate_d1a_smoke.zip](../../releases/download/v0.1.0-final/gate_d1a_smoke.zip) | Final available joint quality evaluation |

The principal closing evidence is contained in
`d1a_summary.csv`, `d1a_frame_metrics.csv`, and
`summary.json` inside `gate_d1a_smoke.zip`.

These artifacts are retained for research transparency
and reproducibility. No further development is planned.

## Acknowledgments and references

- [nuScenes](https://www.nuscenes.org/) — driving dataset and calibration metadata.
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) — pretrained depth estimation.
- [Metric3D](https://github.com/YvanYin/Metric3D) — metric depth estimation.
- [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) — camera-aware metric depth estimation.

Open Reality View is an independent research prototype. It is not affiliated with Tesla and does not claim to reproduce Tesla's proprietary technology.

---

**Final status:** Development discontinued. The code and experimental evidence are preserved for reproducibility and future research. The prototype is not intended for driving assistance, safety-critical perception, or vehicle control.
