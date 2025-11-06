#!/bin/bash
# Convenience script to launch both chat and embedding models for custom_openai configuration
# This matches the setup required by configs/evolution/custom_openai.yaml
#
# Usage: ./launch_custom_openai.sh [--test|--stop|--forward]
#        ./launch_custom_openai.sh --test
#        ./launch_custom_openai.sh --stop
#        ./launch_custom_openai.sh --forward
#
# Environment variables (optional):
#   PARTITION: SLURM partition (e.g., mll, ents, allnodes)
#   ACCOUNT: SLURM account
#   CHAT_GPUS: GPUs for chat model (default: 4)
#   EMBED_GPUS: GPUs for embedding model (default: 4)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Default configuration matching .env
CHAT_PORT="${CHAT_PORT:-11441}"
CHAT_MODEL="${CHAT_MODEL:-Qwen/Qwen2.5-14B-Instruct-AWQ}"
CHAT_MODEL_NAME="${CHAT_MODEL_NAME:-qwen2.5-14b-awq}"
CHAT_GPUS="${CHAT_GPUS:-4}"

EMBED_PORT="${EMBED_PORT:-11440}"
EMBED_MODEL="${EMBED_MODEL:-Qwen/Qwen3-Embedding-8B}"
EMBED_MODEL_NAME="${EMBED_MODEL_NAME:-qwen3-embedding-8b}"
EMBED_GPUS="${EMBED_GPUS:-4}"

# Parse command
if [ "$1" == "--test" ]; then
    echo "Testing chat model..."
    PORT=$CHAT_PORT SERVED_MODEL_NAME=$CHAT_MODEL_NAME "$SCRIPT_DIR/model.sh" --test
    echo ""
    echo "Testing embedding model..."
    PORT=$EMBED_PORT SERVED_MODEL_NAME=$EMBED_MODEL_NAME "$SCRIPT_DIR/embedding_model.sh" --test
    exit 0
elif [ "$1" == "--stop" ]; then
    echo "Stopping all vLLM jobs for user..."
    scancel -u $USER --name=vllm-qwen2.5-14b-awq
    scancel -u $USER --name=vllm-qwen3-embedding-8b
    echo "Jobs cancelled. Check status with: squeue -u \$USER"
    exit 0
elif [ "$1" == "--forward" ]; then
    echo "========================================="
    echo "Setting up SSH port forwarding"
    echo "========================================="

    # Find nodes running vLLM jobs
    CHAT_NODE=$(squeue -u $USER --name=vllm-qwen2.5-14b-awq -h -o "%N" 2>/dev/null | head -1)
    EMBED_NODE=$(squeue -u $USER --name=vllm-qwen3-embedding-8b -h -o "%N" 2>/dev/null | head -1)

    if [ -z "$CHAT_NODE" ] && [ -z "$EMBED_NODE" ]; then
        echo "Error: No vLLM jobs found running."
        echo "Please launch models first with: $0"
        exit 1
    fi

    echo ""
    if [ -n "$CHAT_NODE" ]; then
        echo "Chat model running on: $CHAT_NODE (port $CHAT_PORT)"
    else
        echo "Warning: Chat model job not found"
    fi

    if [ -n "$EMBED_NODE" ]; then
        echo "Embedding model running on: $EMBED_NODE (port $EMBED_PORT)"
    else
        echo "Warning: Embedding model job not found"
    fi

    echo ""
    echo "Setting up port forwarding..."
    echo "Press Ctrl+C to stop forwarding and exit."
    echo ""

    # Cleanup function to kill SSH tunnels on exit
    cleanup() {
        echo ""
        echo "Shutting down port forwarding..."
        if [ -n "$CHAT_PID" ] && kill -0 $CHAT_PID 2>/dev/null; then
            kill $CHAT_PID 2>/dev/null
            echo "✓ Stopped chat model forwarding"
        fi
        if [ -n "$EMBED_PID" ] && kill -0 $EMBED_PID 2>/dev/null; then
            kill $EMBED_PID 2>/dev/null
            echo "✓ Stopped embedding model forwarding"
        fi
        echo "Port forwarding stopped."
        exit 0
    }

    trap cleanup SIGINT SIGTERM EXIT

    # Start SSH tunnels in background
    CHAT_PID=""
    EMBED_PID=""

    if [ -n "$CHAT_NODE" ]; then
        ssh -N -L $CHAT_PORT:localhost:$CHAT_PORT $CHAT_NODE &
        CHAT_PID=$!
        echo "✓ Chat model port forwarding started (PID: $CHAT_PID)"
    fi

    if [ -n "$EMBED_NODE" ]; then
        ssh -N -L $EMBED_PORT:localhost:$EMBED_PORT $EMBED_NODE &
        EMBED_PID=$!
        echo "✓ Embedding model port forwarding started (PID: $EMBED_PID)"
    fi

    echo ""
    echo "========================================="
    echo "Port forwarding is active!"
    echo "========================================="
    echo ""
    echo "You can now test the models in another terminal:"
    echo "  $0 --test"
    echo ""
    echo "This terminal will stay open to maintain the connection."
    echo "Press Ctrl+C to stop forwarding."
    echo ""

    # Wait for both processes (this keeps the script running)
    wait
    exit 0
fi

# Display configuration
echo "========================================="
echo "Custom OpenAI Model Setup"
echo "========================================="
echo "This will launch both models required for custom_openai evolution config:"
echo ""
echo "Chat Model:"
echo "  Model:  $CHAT_MODEL"
echo "  Port:   $CHAT_PORT"
echo "  Name:   $CHAT_MODEL_NAME"
echo "  GPUs:   $CHAT_GPUS"
echo ""
echo "Embedding Model:"
echo "  Model:  $EMBED_MODEL"
echo "  Port:   $EMBED_PORT"
echo "  Name:   $EMBED_MODEL_NAME"
echo "  GPUs:   $EMBED_GPUS"
echo ""
if [ -n "$PARTITION" ]; then
    echo "Partition: $PARTITION"
fi
if [ -n "$ACCOUNT" ]; then
    echo "Account:   $ACCOUNT"
fi
echo "========================================="
echo ""

# Launch chat model
echo "[1/2] Launching chat model..."
PORT=$CHAT_PORT \
MODEL=$CHAT_MODEL \
SERVED_MODEL_NAME=$CHAT_MODEL_NAME \
GPUS=$CHAT_GPUS \
PARTITION=$PARTITION \
ACCOUNT=$ACCOUNT \
"$SCRIPT_DIR/model.sh"

echo ""

# Launch embedding model
echo "[2/2] Launching embedding model..."
PORT=$EMBED_PORT \
MODEL=$EMBED_MODEL \
SERVED_MODEL_NAME=$EMBED_MODEL_NAME \
GPUS=$EMBED_GPUS \
PARTITION=$PARTITION \
ACCOUNT=$ACCOUNT \
"$SCRIPT_DIR/embedding_model.sh"

echo ""
echo "========================================="
echo "Both models have been submitted!"
echo "========================================="
echo ""
echo "Monitor jobs:  squeue -u \$USER"
echo "Test servers:  $0 --test"
echo "Stop servers:  $0 --stop"
echo ""
echo "Once running, update your .env file with:"
echo "  OPENAI_MODEL_NAME=$CHAT_MODEL_NAME"
echo "  OPENAI_BASE_URL=http://localhost:$CHAT_PORT/v1/"
echo "  OPENAI_EMBEDDING_MODEL=$EMBED_MODEL_NAME"
echo "  OPENAI_EMBEDDING_MODEL_BASE_URL=http://localhost:$EMBED_PORT/v1/"
