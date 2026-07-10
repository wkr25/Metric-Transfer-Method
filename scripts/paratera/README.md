# Paratera Scripts

Upload this directory to the Paratera workspace:

```bash
~/METRIC_TRANSFER_PARATERA/20260710_bootstrap/scripts
```

Recommended server-side layout:

```bash
mkdir -p ~/METRIC_TRANSFER_PARATERA/20260710_bootstrap/{src,external,data,checkpoints,feature_stats,outputs,logs,scripts,envs}
```

After uploading, run from:

```bash
cd ~/METRIC_TRANSFER_PARATERA/20260710_bootstrap
chmod +x scripts/smoke_a100_metric_20260710.sh
sbatch --gpus=1 scripts/smoke_a100_metric_20260710.sh
```

Check status and logs:

```bash
squeue -u scx7f0e
ls -lt logs | head
tail -80 logs/metric-smoke-a100-*.out
tail -80 logs/metric-smoke-a100-*.err
```

If the borrowed CASL environment reports `torch 2.1.1+cu121` with
`cuda_available False`, create the project-owned CUDA 11.6 environment:

```bash
cd ~/METRIC_TRANSFER_PARATERA/20260710_bootstrap
chmod +x scripts/setup_env_metric_cu116_20260710.sh
bash scripts/setup_env_metric_cu116_20260710.sh
chmod +x scripts/smoke_a100_metric_env_20260710.sh
sbatch --gpus=1 scripts/smoke_a100_metric_env_20260710.sh
```

Check logs:

```bash
squeue -u scx7f0e
ls -lt logs | head
tail -100 logs/metric-smoke-cu116-*.out
tail -100 logs/metric-smoke-cu116-*.err
```
