#!/bin/bash
# Docker launcher for vLLM embedding models
# Usage: ./embedding_model.sh [--test]
# Environment variables:
#   MODEL: Model to use (default: Qwen/Qwen3-Embedding-8B)
#   PORT: Port to serve on (default: 11440)
#   GPUS: GPUs to use (default: 4,5,6,7)
#   HF_HOME: Hugging Face cache directory (default: /home/asehgal/.cache/huggingface)
#   USER_ARGS: Additional vLLM arguments

if [ "$1" == "--test" ]; then
  TEST_MODE=true
else
  TEST_MODE=false
fi

# Configuration
export PORT="${PORT:-11440}"
export MODEL="${MODEL:-Qwen/Qwen3-Embedding-8B}"
export GPUS="${GPUS:-4,5,6,7}"
export HF_HOME="${HF_HOME:-/home/asehgal/.cache/huggingface}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen3-embedding-8b}"

# Count number of GPUs for tensor-parallel-size
GPU_COUNT=$(echo "$GPUS" | tr ',' '\n' | wc -l)

echo "Configuration:"
echo "  PORT: $PORT"
echo "  MODEL: $MODEL"
echo "  GPUS: $GPUS (count: $GPU_COUNT)"
echo "  HF_HOME: $HF_HOME"
echo "  SERVED_MODEL_NAME: $SERVED_MODEL_NAME"

if [ "$TEST_MODE" = false ]; then
    # Launch the vLLM embedding server with specified arguments
    chmod +x run.sh

    # Set default user args if not provided (with --task embed for embedding models)
    if [ -z "$USER_ARGS" ]; then
        USER_ARGS="--model $MODEL --task embed --dtype bbfloat16 --tensor-parallel-size $GPU_COUNT --gpu-memory-utilization 0.80 --max-model-len 32768 --max-num-seqs 64 --served-model-name $SERVED_MODEL_NAME"
    fi

    CUDA_VISIBLE_DEVICES=$GPUS ./run.sh --user-args "$USER_ARGS"
else
    # Test the embedding server
    echo "Testing vLLM embedding server at http://localhost:$PORT..."
    curl http://localhost:$PORT/v1/embeddings \
        -H "Content-Type: application/json" \
        -d '{
            "model": "'"$SERVED_MODEL_NAME"'",
            "input": ["Instruct: Given a web search query, retrieve relevant passages that answer the query\\nQuery: What is the capital of China?"]
        }'
    echo ""
fi
