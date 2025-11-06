#!/bin/bash -i
# ./run.sh --user-args "--model Qwen/Qwen2.5-14B-Instruct-AWQ --dtype bbfloat16 --tensor-parallel-size 4 --gpu-memory-utilization 0.80 --max-model-len 32768 --max-num-seqs 64 --served-model-name qwen2.5-14b-awq"

# help menu
function show_help() {
    echo "Usage: run.sh [options]"
    echo "Options:"
    echo "  --help          Show this help message"
    echo "  --user-args     Arguments to pass to the vLLM OpenAI server"
}

# parse command line arguments
while [[ "$1" != "" ]]; do
    case $1 in
        --help )
            show_help
            exit 0
            ;;
        --user-args )
            shift
            USER_ARGS="$1"
            ;;
        * )
            echo "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
    shift
done

# Ensure that the Hugging Face cache directory exists. If not, error out.
if [ ! -d "$HF_HOME" ]; then
    echo "Hugging Face cache directory does not exist: $HF_HOME"
    exit 1
fi

# Ensure that a login token is available within the Hugging Face cache directory.
if [ ! -f "$HF_HOME/token" ]; then
    echo "Hugging Face token not found in: $HF_HOME/token"
    exit 1
fi

# print the location of the $HF_HOME directory
echo "Hugging Face cache directory: $HF_HOME"

# ensure user arguments are provided
if [ -z "$USER_ARGS" ]; then
    echo "No user arguments provided. Please specify arguments using --user-args."
    exit 1
fi

# Allow overriding the port via PORT env; default to 30000 to match your previous setup
PORT=${PORT:-30000}

# If you want to force a specific set of GPUs, set CUDA_VISIBLE_DEVICES before calling this script
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4} docker run --gpus all \
    --shm-size 32g \
    -p ${PORT}:${PORT} \
    -v "$HF_HOME":/root/.cache/huggingface \
    -e HUGGING_FACE_HUB_TOKEN="$(cat "$HF_HOME/token")" \
    --ipc=host \
    vllm/vllm-openai:latest \
    --host 0.0.0.0 --port ${PORT} $USER_ARGS
