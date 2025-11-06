# Quick Start: ShinkaEvolve with SLURM

## Prerequisites

- SLURM cluster with nvidia A40 GPUs
- Conda environment `shinka` with ShinkaEvolve installed
- vLLM installed at `/datastor1/atharvas/llm/vllm/.venv` or system-wide
- HuggingFace token at `~/.cache/huggingface/token`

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

## Optional: Port Forwarding to Laptop

To access models from your laptop:

```bash
./launch_custom_openai.sh --forward
```

Keep terminal open while using models.

## Learn More

- [README.md](README.md) - vLLM launcher details
- [SLURM_INTEGRATION.md](SLURM_INTEGRATION.md) - Complete integration guide
