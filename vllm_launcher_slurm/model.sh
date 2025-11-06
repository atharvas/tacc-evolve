#!/bin/bash
# SLURM launcher for vLLM chat/instruct models
# Usage: ./model.sh [--test]
# Environment variables:
#   MODEL: Model to use (default: Qwen/Qwen2.5-14B-Instruct-AWQ)
#   PORT: Port to serve on (default: 11441)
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
export PORT="${PORT:-11441}"
export MODEL="${MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}"
export GPUS="${GPUS:-4}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen2.5-14b-awq}"
export HF_HOME="${HF_HOME:-/datastor1/atharvas/.cache/huggingface}"

echo "========================================="
echo "Configuration:"
echo "  PORT: $PORT"
echo "  MODEL: $MODEL"
echo "  GPUS: $GPUS"
echo "  SERVED_MODEL_NAME: $SERVED_MODEL_NAME"
echo "  HF_HOME: $HF_HOME"
echo "========================================="

if [ "$TEST_MODE" = false ]; then
    # Launch vLLM server via SLURM
    echo "Launching vLLM server via SLURM..."

    # Set default user args if not provided
    if [ -z "$USER_ARGS" ]; then
        USER_ARGS="--dtype float16 --tensor-parallel-size $GPUS --gpu-memory-utilization 0.80 --max-model-len 32768 --max-num-seqs 64 --served-model-name $SERVED_MODEL_NAME"
    else
        USER_ARGS="$USER_ARGS --served-model-name $SERVED_MODEL_NAME"
    fi

    # Build sbatch command with optional parameters
    SBATCH_CMD="sbatch --job-name=vllm-${SERVED_MODEL_NAME} --gres=gpu:nvidia-A40:$GPUS"

    if [ -n "$PARTITION" ]; then
        SBATCH_CMD="$SBATCH_CMD --partition=$PARTITION"
    fi

    if [ -n "$ACCOUNT" ]; then
        SBATCH_CMD="$SBATCH_CMD --account=$ACCOUNT"
    fi

    # Submit SLURM job with environment variables
    JOB_ID=$(PORT=$PORT MODEL=$MODEL GPUS=$GPUS USER_ARGS="$USER_ARGS" HF_HOME=$HF_HOME \
             $SBATCH_CMD "$SCRIPT_DIR/vllm_a40_8x.sbatch" | grep -oP '\d+')

    if [ -n "$JOB_ID" ]; then
        echo "SLURM job submitted successfully! Job ID: $JOB_ID"
        echo ""
        echo "Monitor with: squeue -j $JOB_ID"
        echo "View logs:    tail -f vllm-${SERVED_MODEL_NAME}_${JOB_ID}.out"
        echo "Test server:  $0 --test"
    else
        echo "ERROR: Failed to submit SLURM job"
        exit 1
    fi
else
    # Test the server
    echo "Testing vLLM server at http://localhost:$PORT..."
    curl -s http://localhost:$PORT/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{
            "model": "'"$SERVED_MODEL_NAME"'",
            "messages": [
                {
                    "role": "user",
                    "content": "What is the capital of China?"
                }
            ]
        }' | python3 -m json.tool 2>/dev/null || curl http://localhost:$PORT/v1/chat/completions \
        -H "Content-Type: application/json" \
        -d '{
            "model": "'"$SERVED_MODEL_NAME"'",
            "messages": [
                {
                    "role": "user",
                    "content": "What is the capital of China?"
                }
            ]
        }'
    echo ""
fi
