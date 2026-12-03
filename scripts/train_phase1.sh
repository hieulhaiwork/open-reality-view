#!/usr/bin/env bash
set -euo pipefail

# Cach dung:
#   bash scripts/train_phase1.sh 0 smoke   # Chay thu 5000 buoc (~5 phut) kiem tra loi
#   bash scripts/train_phase1.sh 0 full    # Chay day du 30000 buoc + xuat buffers
SCENE_IDX="${1:-0}"
MODE="${2:-smoke}"

ROOT_DIR="$(pwd)"
DS_DIR="${ROOT_DIR}/third_party/drivestudio"
SCENE_PAD="$(printf "%03d" "${SCENE_IDX}")"
SCENE_DIR="${ROOT_DIR}/data/nuscenes/processed_10Hz/mini/${SCENE_PAD}"
OUT_ROOT="${ROOT_DIR}/outputs/phase1_3dgs"
RUN_NAME="nuscenes_scene_${SCENE_PAD}_${MODE}"

if [[ "${MODE}" == "smoke" ]]; then
  NUM_ITERS=5000
else
  NUM_ITERS=30000
fi

echo "=== Train OmniRe | Scene: ${SCENE_PAD} | Mode: ${MODE} (${NUM_ITERS} iters) ==="
pushd "${DS_DIR}" >/dev/null
PYTHONPATH="${DS_DIR}" python tools/train.py \
  --config_file configs/omnire_extended_cam.yaml \
  --output_root "${OUT_ROOT}" \
  --project open_reality_view \
  --run_name "${RUN_NAME}" \
  dataset=nuscenes/6cams \
  data.scene_idx="${SCENE_IDX}" \
  data.start_timestep=0 \
  data.end_timestep=-1 \
  trainer.optim.num_iters="${NUM_ITERS}" \
  trainer.losses.affine.w=0.00001
popd >/dev/null

CKPT_PATH="$(find "${OUT_ROOT}/open_reality_view/${RUN_NAME}" -name "checkpoint_*_final.pth" | head -n 1)"
if [[ -z "${CKPT_PATH}" ]]; then
  echo "Khong tim thay checkpoint final trong ${OUT_ROOT}/open_reality_view/${RUN_NAME}"
  exit 1
fi

echo "=== Export Chase-Cam Buffers (follow & orbit) ==="
EXPORT_DIR="${ROOT_DIR}/outputs/buffers/scene_${SCENE_PAD}"
PYTHONPATH="${ROOT_DIR}" python src/rendering/export_buffers.py \
  --resume_from "${CKPT_PATH}" \
  --scene_dir "${SCENE_DIR}" \
  --out_dir "${EXPORT_DIR}" \
  --mode follow

PYTHONPATH="${ROOT_DIR}" python src/rendering/export_buffers.py \
  --resume_from "${CKPT_PATH}" \
  --scene_dir "${SCENE_DIR}" \
  --out_dir "${EXPORT_DIR}" \
  --mode orbit

echo "=== HOAN TAT GIAI DOAN 1 CHO SCENE ${SCENE_PAD} ==="