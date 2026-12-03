#!/usr/bin/env bash
set -euo pipefail

# Chay script nay tu thu muc goc open-reality-view tren Vast.ai
ROOT_DIR="$(pwd)"
DS_DIR="${ROOT_DIR}/third_party/drivestudio"

echo "=== 1. Kiem tra 3 file du lieu goc ==="
for f in \
  "${ROOT_DIR}/data/downloads/v1.0-mini.tgz" \
  "${ROOT_DIR}/data/downloads/nuscenes_preprocess_humanpose.zip" \
  "${ROOT_DIR}/data/smpl_models/SMPL_NEUTRAL.pkl"; do
  if [[ ! -f "$f" ]]; then
    echo "THIEU FILE: $f"
    exit 1
  fi
done

echo "=== 2. Giai nen nuScenes raw & gan symlink cho DriveStudio ==="
mkdir -p "${ROOT_DIR}/data/nuscenes/raw"
if [[ ! -d "${ROOT_DIR}/data/nuscenes/raw/v1.0-mini" ]]; then
  tar -xzf "${ROOT_DIR}/data/downloads/v1.0-mini.tgz" -C "${ROOT_DIR}/data/nuscenes/raw"
fi

mkdir -p "${DS_DIR}/data" "${DS_DIR}/smpl_models"
ln -sfn "${ROOT_DIR}/data/nuscenes" "${DS_DIR}/data/nuscenes"
ln -sfn "${ROOT_DIR}/data/smpl_models/SMPL_NEUTRAL.pkl" "${DS_DIR}/smpl_models/SMPL_NEUTRAL.pkl"

echo "=== 3. Cai dat goi phu thuoc ==="
pip install -U pip
pip install -r "${DS_DIR}/requirements.txt"
pip install git+https://github.com/nerfstudio-project/gsplat.git@v1.3.0
pip install nuscenes-devkit transformers accelerate

echo "=== 4. Noi suy nuScenes len 10Hz (interpolate_N=4) ==="
pushd "${DS_DIR}" >/dev/null
PYTHONPATH="${DS_DIR}" python datasets/preprocess.py \
  --data_root data/nuscenes/raw \
  --target_dir data/nuscenes/processed \
  --dataset nuscenes \
  --split v1.0-mini \
  --start_idx 0 \
  --num_scenes 10 \
  --interpolate_N 4 \
  --workers 8 \
  --process_keys images lidar calib dynamic_masks objects
popd >/dev/null

echo "=== 5. Ghep Human Pose cho v1.0-mini ==="
unzip -oq "${ROOT_DIR}/data/downloads/nuscenes_preprocess_humanpose.zip" -d "${ROOT_DIR}/data"

echo "=== 6. Tao Sky Masks bang HuggingFace SegFormer ==="
python "${ROOT_DIR}/src/preprocess/modern_sky_mask.py" \
  --data_root "${ROOT_DIR}/data/nuscenes/processed_10Hz/mini" \
  --batch_size 8

echo "=== HOAN TAT TIEN XU LY! San sang huan luyen OmniRe ==="