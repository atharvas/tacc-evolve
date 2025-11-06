# Quick Start: ShinkaEvolve with SLURM

## Prerequisites

- SLURM cluster with nvidia A40 GPUs
- Conda environment `shinka` with ShinkaEvolve installed
- vLLM installed at `/datastor1/atharvas/llm/vllm/.venv` or system-wide
- HuggingFace token at `~/.cache/huggingface/token`

## 1. Launch Models (One Time)

```bash
cd vllm_launcher_slurm
./launch_custom_openai.sh
```

**Wait for jobs to start** (check with `squeue -u $USER`)

## 1.5. Set Up Port Forwarding

The vLLM servers run on compute nodes, so you need SSH port forwarding to access them.

**In a new terminal**, run:

```bash
cd vllm_launcher_slurm
./launch_custom_openai.sh --forward
```

This command will:
- Detect which nodes your models are running on
- Set up SSH port forwarding automatically
- Run in the foreground (blocking) to keep connections alive
- Clean up connections when you press Ctrl+C

**Keep this terminal open** while using the models. The port forwarding will stay active until you press Ctrl+C.

## 2. Test Models

```bash

 --test
```

You should see responses from both models.

## 3. Run Evolution with SLURM

```bash
cd /datastor1/atharvas/ShinkaEvolve
shinka_launch cluster=slurm_a40 evolution=custom_openai variant=circle_packing_example
```

## That's It!

The evolution will now:
- Generate code using your vLLM models (localhost:11441, localhost:11440)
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
- **Most common**: You forgot to set up port forwarding! Run `./launch_custom_openai.sh --forward` and follow the instructions.
- Models may still be loading. Wait a few minutes and try again.
- Check job logs: `tail -f vllm_launcher_slurm/vllm-*_<JOB_ID>.out`

### Evolution can't connect to models
- Make sure port forwarding is active (step 1.5)
- Alternatively, run evolution on the same node as vLLM, OR
- Update `.env` with the vLLM node hostname instead of localhost

### Jobs pending
- Check available resources: `sinfo`
- Try smaller resource requests in `configs/cluster/slurm_a40.yaml`

## Learn More

- [README.md](README.md) - vLLM launcher details
- [SLURM_INTEGRATION.md](SLURM_INTEGRATION.md) - Complete integration guide
- [../docs/configuration.md](../docs/configuration.md) - ShinkaEvolve configuration
