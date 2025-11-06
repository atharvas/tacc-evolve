#!/bin/bash
# SLURM launcher for vLLM embedding models
# Usage: ./embedding_model.sh [--test]
# Environment variables:
#   MODEL: Model to use (default: Qwen/Qwen3-Embedding-8B)
#   PORT: Port to serve on (default: 11440)
#   GPUS: Number of GPUs (default: 4)
#   PARTITION: SLURM partition (optional, e.g., mll, ents, allnodes)
#   ACCOUNT: SLURM account (optional)
#   USER_ARGS: Additional vLLM arguments

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "$1" == "--test" ]; then
  TEST_MODE=true
else
  TEST_MODE=false
fi

# Configuration
export PORT="${PORT:-11440}"
export MODEL="${MODEL:-Qwen/Qwen3-Embedding-8B}"
export GPUS="${GPUS:-4}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-embedding-8b}"
# Use explicit path, don't rely on $HOME which may differ on compute nodes
export HF_HOME="${HF_HOME:-/datastor1/atharvas/.cache/huggingface}"

if [ "$TEST_MODE" = false ]; then
    # Set default user args if not provided (with --task embed for embedding models)
    if [ -z "$USER_ARGS" ]; then
        USER_ARGS="--task embed --dtype bfloat16 --tensor-parallel-size $GPUS --gpu-memory-utilization 0.80 --max-model-len 32768 --max-num-seqs 64 --served-model-name $SERVED_MODEL_NAME"
    else
        USER_ARGS="$USER_ARGS --served-model-name $SERVED_MODEL_NAME"
    fi
    # Optional fallback to avoid torch.compile if home quota is tight
    if [[ "${DISABLE_COMPILE,,}" =~ ^(1|true|yes)$ ]]; then
        USER_ARGS="$USER_ARGS --enforce-eager"
    fi
    export USER_ARGS
    export GPUS
    export PORT

    # Build sbatch command with optional parameters
    SBATCH_CMD="sbatch --job-name=vllm-${SERVED_MODEL_NAME} --gres=gpu:nvidia-A40:$GPUS --export=ALL"

    if [ -n "$PARTITION" ]; then
        SBATCH_CMD="$SBATCH_CMD --partition=$PARTITION"
    fi

    if [ -n "$ACCOUNT" ]; then
        SBATCH_CMD="$SBATCH_CMD --account=$ACCOUNT"
    fi

    # Submit SLURM job with environment variables explicitly exported
    JOB_ID=$($SBATCH_CMD "$SCRIPT_DIR/vllm_a40_8x.sbatch" | grep -oP '\d+')

    if [ -n "$JOB_ID" ]; then
        echo "Job $JOB_ID submitted (logs: vllm-${SERVED_MODEL_NAME}_${JOB_ID}.out)"
    else
        echo "ERROR: Failed to submit job"
        exit 1
    fi
else
    # Test the embedding server
    curl -s http://localhost:$PORT/v1/embeddings \
        -H "Content-Type: application/json" \
        -d '{
            "model": "'"$SERVED_MODEL_NAME"'",
            "input": ["test"]
        }' | python3 -m json.tool 2>/dev/null || echo "Connection failed"
fi
