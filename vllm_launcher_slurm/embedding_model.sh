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
    # Launch vLLM embedding server via SLURM
    echo "Launching vLLM embedding server via SLURM..."

    # Set default user args if not provided (with --task embed for embedding models)
    if [ -z "$USER_ARGS" ]; then
        USER_ARGS="--task embed --dtype bfloat16 --tensor-parallel-size $GPUS --gpu-memory-utilization 0.80 --max-model-len 32768 --max-num-seqs 64 --served-model-name $SERVED_MODEL_NAME"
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
    # Test the embedding server
    echo "Testing vLLM embedding server at http://localhost:$PORT..."
    curl -s http://localhost:$PORT/v1/embeddings \
        -H "Content-Type: application/json" \
        -d '{
            "model": "'"$SERVED_MODEL_NAME"'",
            "input": ["Instruct: Given a web search query, retrieve relevant passages that answer the query\\nQuery: What is the capital of China?"]
        }' | python3 -m json.tool 2>/dev/null || curl http://localhost:$PORT/v1/embeddings \
        -H "Content-Type: application/json" \
        -d '{
            "model": "'"$SERVED_MODEL_NAME"'",
            "input": ["Instruct: Given a web search query, retrieve relevant passages that answer the query\\nQuery: What is the capital of China?"]
        }'
    echo ""
fi
