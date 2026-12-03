#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Open Reality View - Full Automated Vast.ai Setup, Preprocess & Optional Train
#
# Bien moi truong tuy chon:
#   HF_DATASET_REPO  : Kho private HF (vd: hieulhaiwork/orv-assets)
#   HF_TOKEN         : Access token quyen Write (neu muon auto-upload outputs)
#   RUN_SCENES       : Danh sach scene muon train luon (vd: "0" hoac "0 8")
#   TRAIN_MODE       : "smoke" (5000 buoc, mac dinh) hoac "full" (30000 buoc)
#   UPLOAD_OUTPUTS   : "1" de tu dong day outputs/ len lai HF sau khi train xong
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DS_DIR="${ROOT_DIR}/third_party/drivestudio"
ENV_NAME="${ENV_NAME:-drivestudio}"
HF_DATASET_REPO="${HF_DATASET_REPO:-hieulhwork24/orv-assets}"
HF_TOKEN="${HF_TOKEN:-}"
RUN_SCENES="${RUN_SCENES:-}"
TRAIN_MODE="${TRAIN_MODE:-smoke}"
UPLOAD_OUTPUTS="${UPLOAD_OUTPUTS:-0}"

export DEBIAN_FRONTEND=noninteractive
export MAX_JOBS="$(nproc)"
export FORCE_CUDA=1
export HF_XET_HIGH_PERFORMANCE=1

cd "${ROOT_DIR}"
mkdir -p data/downloads data/smpl_models data/nuscenes/raw outputs logs

log() {
  echo -e "\n[$(date '+%H:%M:%S')] === $* ==="
}

# 1. Cai dat goi he thong can thiet (thuong thieu tren Vast.ai minimal container)
log "1/9 Cai dat system dependencies (apt)"
if command -v apt-get >/dev/null 2>&1; then
  apt-get update -qq
  apt-get install -y -qq git unzip ffmpeg ninja-build libgl1 libglib2.0-0 >/dev/null
fi

# 2. Dam bao submodule (bao gom third_party/smplx) da duoc keo day du
log "2/9 Khoi tao Git submodules"
git submodule update --init --recursive

# 3. Tao va kich hoat Conda env Python 3.9 (khop open3d==0.16.0 & numpy<2)
log "3/9 Thiet lap Conda environment (${ENV_NAME}, Python 3.9)"
CONDA_SH=""
for candidate in \
  "/opt/conda/etc/profile.d/conda.sh" \
  "/root/miniconda3/etc/profile.d/conda.sh" \
  "${HOME}/miniconda3/etc/profile.d/conda.sh" \
  "${HOME}/anaconda3/etc/profile.d/conda.sh"; do
  if [[ -f "${candidate}" ]]; then
    CONDA_SH="${candidate}"
    break
  fi
done

if [[ -z "${CONDA_SH}" ]]; then
  echo "LOI: Khong tim thay conda.sh. Hay chon template Vast.ai co san PyTorch/Conda."
  exit 1
fi

# shellcheck disable=SC1090
source "${CONDA_SH}"
if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -n "${ENV_NAME}" python=3.9 -y -q
fi
set +u
conda activate "${ENV_NAME}"
set -u
python --version

# 4. Keo 3 file du lieu tu Private Hugging Face neu chua co san trong data/
log "4/9 Kiem tra & tai du lieu goc tu Hugging Face"
pip install -U -q pip wheel setuptools huggingface_hub

NEED_DOWNLOAD=0
for f in \
  "${ROOT_DIR}/data/downloads/v1.0-mini.tgz" \
  "${ROOT_DIR}/data/downloads/nuscenes_preprocess_humanpose.zip" \
  "${ROOT_DIR}/data/smpl_models/SMPL_NEUTRAL.pkl"; do
  if [[ ! -f "$f" ]]; then
    NEED_DOWNLOAD=1
  fi
done

if [[ "${NEED_DOWNLOAD}" -eq 1 ]]; then
  if [[ -z "${HF_DATASET_REPO}" || -z "${HF_TOKEN}" ]]; then
    echo "LOI: Thieu file trong data/ va chua truyen HF_DATASET_REPO / HF_TOKEN."
    exit 1
  fi
  if command -v hf >/dev/null 2>&1; then
    hf download "${HF_DATASET_REPO}" --repo-type dataset --local-dir "${ROOT_DIR}/data" --token "${HF_TOKEN}"
  else
    huggingface-cli download "${HF_DATASET_REPO}" --repo-type dataset --local-dir "${ROOT_DIR}/data" --token "${HF_TOKEN}"
  fi
fi

for f in \
  "${ROOT_DIR}/data/downloads/v1.0-mini.tgz" \
  "${ROOT_DIR}/data/downloads/nuscenes_preprocess_humanpose.zip" \
  "${ROOT_DIR}/data/smpl_models/SMPL_NEUTRAL.pkl"; do
  if [[ ! -f "$f" ]]; then
    echo "LOI: Van thieu file bat buoc sau khi tai: $f"
    exit 1
  fi
done

# 5. Cai PyTorch dung phien ban CUDA cua container + DriveStudio + CUDA extensions
log "5/9 Cai dat PyTorch, DriveStudio & CUDA extensions (gsplat, pytorch3d, nvdiffrast, smplx)"
CUDA_VER="$(nvcc --version | sed -n 's/.*release \([0-9]\+\.[0-9]\+\).*/\1/p' | head -n 1 || echo "12.1")"
echo "Detected nvcc CUDA version: ${CUDA_VER}"

if ! python -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  if [[ "${CUDA_VER}" == 12.4* || "${CUDA_VER}" == 12.5* || "${CUDA_VER}" == 12.6* ]]; then
    pip install -q torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124
  elif [[ "${CUDA_VER}" == 12.* ]]; then
    pip install -q torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
  else
    pip install -q torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118
  fi
fi

# Loc bo dong torch/torchvision/torchaudio trong requirements.txt cua DriveStudio de khong bi ha ve cu117
FILTERED_REQ="/tmp/drivestudio_req_filtered.txt"
grep -Ev '^[[:space:]]*(torch|torchvision|torchaudio)([=<>!~]|$)' "${DS_DIR}/requirements.txt" > "${FILTERED_REQ}"
pip install -q -r "${FILTERED_REQ}"

# Cai cac goi bo sung cho pipeline Open Reality View (giu numpy < 2)
pip install -q "numpy<2" nuscenes-devkit "transformers>=4.40" accelerate pyyaml huggingface_hub

# Cai cac CUDA extension + smplx
python -c "import gsplat" >/dev/null 2>&1 || \
  pip install -q --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@v1.3.0"
python -c "import nvdiffrast" >/dev/null 2>&1 || \
  pip install -q --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
python -c "import pytorch3d" >/dev/null 2>&1 || \
  pip install -q --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"

if [[ -d "${DS_DIR}/third_party/smplx" ]]; then
  pip install -q -e "${DS_DIR}/third_party/smplx"
fi

# 6. Giai nen nuScenes raw & gan symlink vao DriveStudio
log "6/9 Giai nen v1.0-mini & gan symlink"
if [[ ! -d "${ROOT_DIR}/data/nuscenes/raw/v1.0-mini" ]]; then
  tar -xzf "${ROOT_DIR}/data/downloads/v1.0-mini.tgz" -C "${ROOT_DIR}/data/nuscenes/raw"
fi
mkdir -p "${DS_DIR}/data" "${DS_DIR}/smpl_models"
ln -sfn "${ROOT_DIR}/data/nuscenes" "${DS_DIR}/data/nuscenes"
ln -sfn "${ROOT_DIR}/data/smpl_models/SMPL_NEUTRAL.pkl" "${DS_DIR}/smpl_models/SMPL_NEUTRAL.pkl"

# 7. Noi suy nuScenes len 10Hz & ghep Human Pose
log "7/9 Noi suy nuScenes len 10Hz (interpolate_N=4) & ghep Human Pose"
PROCESSED_MINI="${ROOT_DIR}/data/nuscenes/processed_10Hz/mini"
WORKERS=$(( $(nproc) > 16 ? 16 : $(nproc) ))

if [[ ! -d "${PROCESSED_MINI}/000/images" ]]; then
  pushd "${DS_DIR}" >/dev/null
  PYTHONPATH="${DS_DIR}" python datasets/preprocess.py \
    --data_root data/nuscenes/raw \
    --target_dir data/nuscenes/processed \
    --dataset nuscenes \
    --split v1.0-mini \
    --start_idx 0 \
    --num_scenes 10 \
    --interpolate_N 4 \
    --workers "${WORKERS}" \
    --process_keys images lidar calib dynamic_masks objects
  popd >/dev/null
else
  echo "Da co processed_10Hz/mini, bo qua buoc noi suy."
fi

if [[ ! -d "${PROCESSED_MINI}/000/humanpose" ]]; then
  unzip -oq "${ROOT_DIR}/data/downloads/nuscenes_preprocess_humanpose.zip" -d "${ROOT_DIR}/data"
fi

# 8. Sinh Sky Masks bang HuggingFace SegFormer-B5
log "8/9 Sinh Sky Masks bang HuggingFace SegFormer-B5"
PYTHONPATH="${ROOT_DIR}" python "${ROOT_DIR}/src/preprocess/modern_sky_mask.py" \
  --data_root "${PROCESSED_MINI}" \
  --batch_size 8

# 9. (Tuy chon) Tu dong train OmniRe + xuat buffers + upload ket qua len HF
if [[ -n "${RUN_SCENES}" ]]; then
  log "9/9 Tu dong chay Phase 1 Train & Export cho cac scene: ${RUN_SCENES} (mode=${TRAIN_MODE})"
  for scene_idx in ${RUN_SCENES}; do
    bash "${ROOT_DIR}/scripts/train_phase1.sh" "${scene_idx}" "${TRAIN_MODE}"
  done

  if [[ "${UPLOAD_OUTPUTS}" == "1" && -n "${HF_DATASET_REPO}" && -n "${HF_TOKEN}" ]]; then
    log "Tu dong sao luu outputs/ len Private Hugging Face (${HF_DATASET_REPO})"
    if command -v hf >/dev/null 2>&1; then
      hf upload "${HF_DATASET_REPO}" "${ROOT_DIR}/outputs" "outputs_phase1_${TRAIN_MODE}" --repo-type dataset --token "${HF_TOKEN}"
    else
      huggingface-cli upload "${HF_DATASET_REPO}" "${ROOT_DIR}/outputs" "outputs_phase1_${TRAIN_MODE}" --repo-type dataset --token "${HF_TOKEN}"
    fi
  fi
else
  log "9/9 HOAN TAT SETUP & TIEN XU LY! Chay train thu: bash scripts/train_phase1.sh 0 smoke"
fi