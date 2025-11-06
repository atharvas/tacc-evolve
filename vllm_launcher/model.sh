#!/bin/bash -i
# if --test is passed, run a test inference instead of launching the server

if [ "$1" == "--test" ]; then
  TEST_MODE=true
else
  TEST_MODE=false
fi

export PORT=11441
echo "Running on port: $PORT"

if [ "$TEST_MODE" = false ]; then
    # Launch the vLLM model server with specified arguments
    chmod +x run.sh
    HF_HOME=/home/asehgal/.cache/huggingface
    CUDA_VISIBLE_DEVICES=0,1,2,3 ./run.sh \
        --user-args "\
        --model Qwen/Qwen2.5-14B-Instruct-AWQ \
        --dtype float16 \
        --tensor-parallel-size 4 \
        --gpu-memory-utilization 0.80 \
        --max-model-len 32768 \
        --max-num-seqs 64 \
        --served-model-name qwen2.5-14b-awq" 
else
    curl http://localhost:$PORT/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
            "model": "qwen2.5-14b-awq",
            "messages": [
            {
                "role": "user",
                "content": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: What is the capital of China?"
            }
            ]
        }'
fi