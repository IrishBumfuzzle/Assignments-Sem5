#!/bin/bash
#SBATCH --job-name=a3-setup
#SBATCH --partition=u22
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode066,gnode077
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/home2/ojas.k/ANLP_a3/logs/setup-%j.log
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$HOME/.cache/uv"
export UV_HTTP_TIMEOUT=600
export UV_CONCURRENT_DOWNLOADS=4
cd /home2/ojas.k/ANLP_a3
nvidia-smi -L
uv sync
source .venv/bin/activate
python -c "import torch, torch_geometric; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported(including_emulation=False))"
python -m pytest tests -q -x
echo SETUP OK
