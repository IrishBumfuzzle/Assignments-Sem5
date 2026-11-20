export REPO="${REPO:-/home2/ojas.k/ANLP_a3}"
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$HOME/.cache/uv"
export HF_HOME="$HOME/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export WANDB_MODE=offline
export WANDB_DIR="$REPO"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1
cd "$REPO"
source "$REPO/.venv/bin/activate"
echo "[env] node=$(hostname) job=${SLURM_JOB_ID:-none} gpus=${CUDA_VISIBLE_DEVICES:-none}"
python -c "import torch; p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None; print('[env]', p.name if p else 'cpu', torch.__version__)"
if [ -n "${SLURM_JOB_GPUS:-}${CUDA_VISIBLE_DEVICES:-}" ]; then
  python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "[env] FATAL: CUDA unavailable on $(hostname)"; exit 1; }
fi
