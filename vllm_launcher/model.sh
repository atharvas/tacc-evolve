#!/bin/bash
# Docker launcher for vLLM chat/instruct models
# Usage: ./model.sh [--test]
# Environment variables:
#   MODEL: Model to use (default: Qwen/Qwen2.5-14B-Instruct-AWQ)
#   PORT: Port to serve on (default: 11441)
#   GPUS: GPUs to use (default: 0,1,2,3)
#   HF_HOME: Hugging Face cache directory (default: /home/asehgal/.cache/huggingface)
#   USER_ARGS: Additional vLLM arguments

if [ "$1" == "--test" ]; then
  TEST_MODE=true
else
  TEST_MODE=false
fi

# Configuration
export PORT="${PORT:-11441}"
export MODEL="${MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}"
export GPUS="${GPUS:-0,1,2,3}"
export HF_HOME="${HF_HOME:-/home/asehgal/.cache/huggingface}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen2.5-14b-awq}"

# Count number of GPUs for tensor-parallel-size
GPU_COUNT=$(echo "$GPUS" | tr ',' '\n' | wc -l)

echo "Configuration:"
echo "  PORT: $PORT"
echo "  MODEL: $MODEL"
echo "  GPUS: $GPUS (count: $GPU_COUNT)"
echo "  HF_HOME: $HF_HOME"
echo "  SERVED_MODEL_NAME: $SERVED_MODEL_NAME"

if [ "$TEST_MODE" = false ]; then
    # Launch the vLLM model server with specified arguments
    chmod +x run.sh

    # Set default user args if not provided
    if [ -z "$USER_ARGS" ]; then
        USER_ARGS="--model $MODEL --dtype float16 --tensor-parallel-size $GPU_COUNT --gpu-memory-utilization 0.80 --max-model-len 32768 --max-num-seqs 64 --served-model-name $SERVED_MODEL_NAME"
    fi

    CUDA_VISIBLE_DEVICES=$GPUS ./run.sh --user-args "$USER_ARGS"
else
    # Test the server
    echo "Testing vLLM server at http://localhost:$PORT..."
    curl http://localhost:$PORT/v1/chat/completions \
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