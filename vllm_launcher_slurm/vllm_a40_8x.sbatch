#!/bin/bash
#SBATCH --job-name=vllm-a40
#SBATCH --nodes=1
#SBATCH --gres=gpu:nvidia-A40:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=10:00:00
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err
#SBATCH --export=ALL

# NOTE: Adjust these to match your cluster setup
# SBATCH --partition=mll
# SBATCH --account=your_account

# Detect vLLM installation
VLLM_PATH="${VLLM_PATH:-/datastor1/atharvas/llm/vllm}"
if [[ -d "$VLLM_PATH/.venv" ]]; then
  cd "$VLLM_PATH"
  source .venv/bin/activate
  echo "[INFO] Using vLLM from: $VLLM_PATH"
elif command -v vllm &> /dev/null; then
  echo "[INFO] Using system vLLM installation"
else
  echo "[ERROR] vLLM not found. Set VLLM_PATH or install vLLM" >&2
  exit 1
fi

# Configuration with sensible defaults
PORT="${PORT:-30000}"
HF_HOME="${HF_HOME:-/datastor1/atharvas/.cache/huggingface}"
MODEL="${MODEL:-meta-llama/Llama-3.3-70B-Instruct}"
GPUS="${GPUS:-4}"  # Number of GPUs to use

# Default args if not provided
if [[ -z "$USER_ARGS" ]]; then
  USER_ARGS="--dtype float16 --tensor-parallel-size $GPUS --gpu-memory-utilization 0.90 --max-num-seqs 64 --max-model-len 32768"
fi

# Validate HF_HOME
if [[ ! -d "$HF_HOME" ]]; then
  echo "[ERROR] Hugging Face cache directory does not exist: $HF_HOME" >&2
  exit 1
fi

# Handle HuggingFace token
if [[ -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
  if [[ -f "$HF_HOME/token" ]]; then
    export HUGGING_FACE_HUB_TOKEN="$(cat "$HF_HOME/token")"
  else
    echo "[WARNING] Hugging Face token not found; some models may not be accessible" >&2
  fi
fi

# System tuning
ulimit -n 65535 || true
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}

# Print configuration
HOSTNAME_NOW="$(hostname)"
echo "Job $SLURM_JOB_ID on $HOSTNAME_NOW"
echo "Model: $MODEL"
echo "Port: $PORT"
echo "Access: http://${HOSTNAME_NOW}:${PORT}/v1/"
echo "Forward: ssh -N -L ${PORT}:localhost:${PORT} ${USER}@${HOSTNAME_NOW}"

# Launch vLLM OpenAI-compatible server
srun --export=ALL --ntasks=1 \
  vllm serve "$MODEL" \
    --host 0.0.0.0 \
    --port "$PORT" \
    --download-dir "$HF_HOME" \
    $USER_ARGS
