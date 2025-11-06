#!/bin/bash
# Convenience script to launch both chat and embedding models for custom_openai configuration
# This matches the setup required by configs/evolution/custom_openai.yaml
#
# Usage: ./launch_custom_openai.sh [--test|--stop|--forward|--update-env]
#        ./launch_custom_openai.sh --test
#        ./launch_custom_openai.sh --stop
#        ./launch_custom_openai.sh --forward
#        ./launch_custom_openai.sh --update-env
#
# Environment variables (optional):
#   PARTITION: SLURM partition (e.g., mll, ents, allnodes)
#   ACCOUNT: SLURM account
#   CHAT_GPUS: GPUs for chat model (default: 4)
#   EMBED_GPUS: GPUs for embedding model (default: 4)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Default configuration matching .env
CHAT_PORT="${CHAT_PORT:-11441}"
CHAT_MODEL="${CHAT_MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
CHAT_MODEL_NAME="${CHAT_MODEL_NAME:-qwen3-coder-30b-a3b-instruct}"
CHAT_GPUS="${CHAT_GPUS:-8}"  # Qwen3-Coder-30B needs 8 GPUs

EMBED_PORT="${EMBED_PORT:-11440}"
EMBED_MODEL="${EMBED_MODEL:-Qwen/Qwen3-Embedding-8B}"
EMBED_MODEL_NAME="${EMBED_MODEL_NAME:-qwen3-embedding-8b}"
EMBED_GPUS="${EMBED_GPUS:-4}"

# Parse command
if [ "$1" == "--test" ]; then
    # Find nodes running vLLM jobs using configured model names
    CHAT_NODE=$(squeue -u $USER --name=vllm-$CHAT_MODEL_NAME -h -o "%N" 2>/dev/null | head -1)
    EMBED_NODE=$(squeue -u $USER --name=vllm-$EMBED_MODEL_NAME -h -o "%N" 2>/dev/null | head -1)

    if [ -z "$CHAT_NODE" ] && [ -z "$EMBED_NODE" ]; then
        echo "Error: No vLLM jobs found running"
        exit 1
    fi

    # Test chat model
    if [ -n "$CHAT_NODE" ]; then
        echo "Testing chat model at $CHAT_NODE:$CHAT_PORT"
        echo "$CHAT_MODEL_NAME:"
        RESPONSE=$(curl -s "http://$CHAT_NODE:$CHAT_PORT/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d '{
                "model": "'"$CHAT_MODEL_NAME"'",
                "messages": [{"role": "user", "content": "What is the capital of Georgia?"}]
            }' 2>&1)

        if echo "$RESPONSE" | grep -q "choices"; then
            echo "  OK: $(echo "$RESPONSE" | python3 -c "import sys, json; print(json.load(sys.stdin)['choices'][0]['message']['content'])" 2>/dev/null || echo "response received")"
        else
            echo "  FAIL: $RESPONSE"
        fi
    else
        echo "Chat model job not found"
    fi

    # Test embedding model
    if [ -n "$EMBED_NODE" ]; then
        echo "Testing embedding model at $EMBED_NODE:$EMBED_PORT"
        RESPONSE=$(curl -s "http://$EMBED_NODE:$EMBED_PORT/v1/embeddings" \
            -H "Content-Type: application/json" \
            -d '{
                "model": "'"$EMBED_MODEL_NAME"'",
                "input": "test embedding"
            }' 2>&1)
        echo "$EMBED_MODEL_NAME:"
        if echo "$RESPONSE" | grep -q "embedding"; then
            DIMS=$(echo "$RESPONSE" | python3 -c "import sys, json; print(len(json.load(sys.stdin)['data'][0]['embedding']))" 2>/dev/null || echo "unknown")
            echo "  OK: embedding dims=$DIMS"
        else
            echo "  FAIL: $RESPONSE"
        fi
    else
        echo "Embedding model job not found"
    fi
    exit 0
elif [ "$1" == "--stop" ]; then
    scancel -u $USER --name=vllm-$CHAT_MODEL_NAME
    scancel -u $USER --name=vllm-$EMBED_MODEL_NAME
    echo "Jobs cancelled"
    exit 0
elif [ "$1" == "--forward" ]; then
    # Find nodes running vLLM jobs using configured model names
    CHAT_NODE=$(squeue -u $USER --name=vllm-$CHAT_MODEL_NAME -h -o "%N" 2>/dev/null | head -1)
    EMBED_NODE=$(squeue -u $USER --name=vllm-$EMBED_MODEL_NAME -h -o "%N" 2>/dev/null | head -1)

    if [ -z "$CHAT_NODE" ] && [ -z "$EMBED_NODE" ]; then
        echo "Error: No vLLM jobs found running"
        exit 1
    fi

    [ -n "$CHAT_NODE" ] && echo "Chat: $CHAT_NODE:$CHAT_PORT"
    [ -n "$EMBED_NODE" ] && echo "Embed: $EMBED_NODE:$EMBED_PORT"

    # Cleanup function to kill SSH tunnels on exit
    cleanup() {
        [ -n "$CHAT_PID" ] && kill $CHAT_PID 2>/dev/null
        [ -n "$EMBED_PID" ] && kill $EMBED_PID 2>/dev/null
        exit 0
    }

    trap cleanup SIGINT SIGTERM EXIT

    # Start SSH tunnels in background
    CHAT_PID=""
    EMBED_PID=""

    if [ -n "$CHAT_NODE" ]; then
        ssh -N -L $CHAT_PORT:localhost:$CHAT_PORT $CHAT_NODE &
        CHAT_PID=$!
    fi

    if [ -n "$EMBED_NODE" ]; then
        ssh -N -L $EMBED_PORT:localhost:$EMBED_PORT $EMBED_NODE &
        EMBED_PID=$!
    fi

    echo "Port forwarding active. Press Ctrl+C to stop."
    wait
    exit 0
elif [ "$1" == "--update-env" ]; then
    # Find nodes running vLLM jobs using configured model names
    CHAT_NODE=$(squeue -u $USER --name=vllm-$CHAT_MODEL_NAME -h -o "%N" 2>/dev/null | head -1)
    EMBED_NODE=$(squeue -u $USER --name=vllm-$EMBED_MODEL_NAME -h -o "%N" 2>/dev/null | head -1)

    if [ -z "$CHAT_NODE" ] || [ -z "$EMBED_NODE" ]; then
        echo "Error: Missing jobs"
        [ -z "$CHAT_NODE" ] && echo "  Chat model not found (looking for: vllm-$CHAT_MODEL_NAME)"
        [ -z "$EMBED_NODE" ] && echo "  Embedding model not found (looking for: vllm-$EMBED_MODEL_NAME)"
        echo ""
        echo "Current jobs:"
        squeue -u $USER
        exit 1
    fi

    # Locate .env file
    PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    ENV_FILE="$PROJECT_ROOT/.env"

    if [ ! -f "$ENV_FILE" ]; then
        echo "Error: .env file not found at $ENV_FILE"
        exit 1
    fi

    # Create backup
    cp "$ENV_FILE" "$ENV_FILE.backup.$(date +%s)"

    # Update URLs in .env file
    sed -i "s|OPENAI_BASE_URL=.*|OPENAI_BASE_URL=http://$CHAT_NODE:$CHAT_PORT/v1/|" "$ENV_FILE"
    sed -i "s|OPENAI_EMBEDDING_MODEL_BASE_URL=.*|OPENAI_EMBEDDING_MODEL_BASE_URL=http://$EMBED_NODE:$EMBED_PORT/v1/|" "$ENV_FILE"

    echo "Updated .env:"
    echo "  OPENAI_BASE_URL=http://$CHAT_NODE:$CHAT_PORT/v1/"
    echo "  OPENAI_EMBEDDING_MODEL_BASE_URL=http://$EMBED_NODE:$EMBED_PORT/v1/"
    exit 0
fi

# Launch chat model
echo "Launching chat model ($CHAT_MODEL_NAME on port $CHAT_PORT)..."
PORT=$CHAT_PORT \
MODEL=$CHAT_MODEL \
SERVED_MODEL_NAME=$CHAT_MODEL_NAME \
GPUS=$CHAT_GPUS \
PARTITION=$PARTITION \
ACCOUNT=$ACCOUNT \
"$SCRIPT_DIR/model.sh"

# Launch embedding model
echo "Launching embedding model ($EMBED_MODEL_NAME on port $EMBED_PORT)..."
PORT=$EMBED_PORT \
MODEL=$EMBED_MODEL \
SERVED_MODEL_NAME=$EMBED_MODEL_NAME \
GPUS=$EMBED_GPUS \
PARTITION=$PARTITION \
ACCOUNT=$ACCOUNT \
"$SCRIPT_DIR/embedding_model.sh"

echo ""
echo "Jobs submitted. Next steps:"
echo "  $0 --update-env  # Update .env with node hostnames"
echo "  $0 --test        # Test servers"
