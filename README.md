# HPC-evolve

The core purpose of this repository is to document how to use code generation tools (here: ShinkaEvolve) for last-mile bottlenecks in scientific HPC clusters (here: TACC). 

## Prerequisites

- SLURM cluster with GPUs
- vLLM installation possible.
- HuggingFace repo that is in environment variable `$HF_HOME`

This repository was set up to work with the IFML cluster. The below section is left empty to document the steps needed to get things working on TACC.

```bash

# Q: Where to install $HF_HOME ?

# Q: Right now, we'll need to install a uv environment with  vllm. Can we use docker / apptainer instead?

```


Make a `.env` file with variables for a local or online model:

```
OPENAI_MODEL_NAME=qwen3-coder-30b-a3b-instruct
OPENAI_API_KEY="no-verification"
OPENAI_BASE_URL=http://slurm-node-006:11441/v1/

OPENAI_EMBEDDING_MODEL=qwen3-embedding-8b
OPENAI_EMBEDDING_MODEL_API_KEY="no-verification"
OPENAI_EMBEDDING_MODEL_BASE_URL=http://slurm-node-001:11440/v1/
```

## 1. Launch Models

```bash
cd vllm_launcher_slurm
./launch_custom_openai.sh
```

Wait for jobs to start: `squeue -u $USER`

## 2. Update .env with Node Hostnames

```bash
./launch_custom_openai.sh --update-env
```

This automatically updates `.env` with the correct compute node URLs.

## 3. Test Models

```bash
./launch_custom_openai.sh --test
```

You should see responses from both models.

## 4. Run Evolution with SLURM

```bash
cd /datastor1/atharvas/ShinkaEvolve
source .venv/bin/activate
shinka_launch cluster=slurm_a40 evolution=custom_openai variant=circle_packing_example
```

## That's It!

The evolution will now:
- Generate code using your vLLM models on compute nodes
- Submit each evaluation as a SLURM job
- Run evaluations in parallel across cluster nodes
- Save results to `results/shinka_circle_packing/`

## Visualizing Results

```bash
cd /datastor1/atharvas/ShinkaEvolve
source .venv/bin/activate
shinka_visualize
```


## Monitor Progress

```bash
# Check evolution jobs
squeue -u $USER

# View evolution progress
tail -f results/shinka_*/*/evolution.log

# Check vLLM servers
./vllm_launcher_slurm/launch_custom_openai.sh --test
```

## Stop Everything

```bash
# Stop vLLM servers
./vllm_launcher_slurm/launch_custom_openai.sh --stop

# Cancel evolution jobs (if needed)
scancel -u $USER
```

## Common Issues

### "Connection refused" when testing models
- Models may still be loading. Wait a few minutes and try again.
- Run `./launch_custom_openai.sh --update-env` to refresh node hostnames.
- Check job logs: `tail -f vllm-*_<JOB_ID>.out`

### Evolution can't connect to models
- Run `./launch_custom_openai.sh --update-env` to update `.env` with correct hostnames.
- Verify with `./launch_custom_openai.sh --test`

### Jobs pending
- Check available resources: `sinfo`
- Try smaller resource requests in `configs/cluster/slurm_a40.yaml`
