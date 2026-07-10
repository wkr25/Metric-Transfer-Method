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

