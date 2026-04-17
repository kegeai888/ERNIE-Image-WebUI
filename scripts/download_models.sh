#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${ROOT_DIR}/models"
mkdir -p "${MODELS_DIR}"

python -m pip install "huggingface_hub[cli]"

export HF_ENDPOINT="http://hf.x-gpu.com"
export HF_HUB_DOWNLOAD_TIMEOUT="180"

check_model_dir() {
  local model_dir="$1"
  local model_name="$2"

  test -f "${model_dir}/model_index.json" || { echo "missing model_index.json: ${model_name}"; exit 1; }
  test -d "${model_dir}/transformer" || { echo "missing transformer/: ${model_name}"; exit 1; }
  test -d "${model_dir}/vae" || { echo "missing vae/: ${model_name}"; exit 1; }
  test -d "${model_dir}/tokenizer" || { echo "missing tokenizer/: ${model_name}"; exit 1; }
}

hf download Baidu/ERNIE-Image --local-dir "${MODELS_DIR}/ERNIE-Image"
hf download Baidu/ERNIE-Image-Turbo --local-dir "${MODELS_DIR}/ERNIE-Image-Turbo"

check_model_dir "${MODELS_DIR}/ERNIE-Image" "ERNIE-Image"
check_model_dir "${MODELS_DIR}/ERNIE-Image-Turbo" "ERNIE-Image-Turbo"

echo "All model files look complete."
