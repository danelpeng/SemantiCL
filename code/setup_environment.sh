#!/usr/bin/env bash
set -euo pipefail

CUDA_VERSION="${1:-11.8}"
ENV_NAME="${2:-semanticl}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if ! command -v conda >/dev/null 2>&1; then
    echo "conda was not found. Install Miniconda or Anaconda first." >&2
    exit 1
fi

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    conda create --name "${ENV_NAME}" python=3.8 -y
fi

conda install --name "${ENV_NAME}" \
    pytorch==2.0.1 \
    torchvision==0.15.2 \
    pytorch-cuda="${CUDA_VERSION}" \
    -c pytorch -c nvidia -y

conda run --name "${ENV_NAME}" \
    python -m pip install --requirement "${REPO_ROOT}/requirements.txt"

echo "Environment '${ENV_NAME}' is ready."
echo "Activate it with: conda activate ${ENV_NAME}"
