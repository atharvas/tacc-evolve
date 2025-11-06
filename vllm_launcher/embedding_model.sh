#!/bin/bash -i
# Launch a vLLM server for an EMBEDDING model
# if --test is passed, run a test inference instead of launching the server

if [ "$1" == "--test" ]; then
  TEST_MODE=true
else
  TEST_MODE=false
fi

export PORT=11440
echo "Running on port: $PORT"

if [ "$TEST_MODE" = false ]; then
    # Launch the vLLM model server with specified arguments
    chmod +x run.sh
    HF_HOME=/home/asehgal/.cache/huggingface
    CUDA_VISIBLE_DEVICES=4,5,6,7 ./run.sh \
    --user-args "\
        --model Qwen/Qwen3-Embedding-8B \
        --task embed \
        --dtype bfloat16 \
        --tensor-parallel-size 4 \
        --gpu-memory-utilization 0.80 \
        --max-model-len 32768 \
        --max-num-seqs 64 \
        --served-model-name qwen3-embedding-8b"
else
    curl http://localhost:$PORT/v1/embeddings \
    -H "Content-Type: application/json" \
    -d '{
            "model": "qwen3-embedding-8b",
            "input": ["Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: What is the capital of China?"]
        }'
fi
