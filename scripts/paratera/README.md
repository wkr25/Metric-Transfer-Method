# Paratera Scripts

Upload this directory to the Paratera workspace:

```bash
~/METRIC_TRANSFER_PARATERA/20260710_bootstrap/scripts
```

Recommended server-side layout:

```bash
mkdir -p ~/METRIC_TRANSFER_PARATERA/20260710_bootstrap/{src,external,data,checkpoints,feature_stats,outputs,logs,scripts,envs}
```

Or use the layout helper:

```bash
cd ~/METRIC_TRANSFER_PARATERA/20260710_bootstrap
chmod +x scripts/bootstrap_project_layout_20260711.sh
bash scripts/bootstrap_project_layout_20260711.sh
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

Step 3 training-column smoke starts from one baseline checkpoint and runs a
very short flow-continuation column. Upload `flow_0160000.pt` to:

```bash
~/METRIC_TRANSFER_PARATERA/20260710_bootstrap/checkpoints/flow_0160000.pt
```

Set `DATA_PATH` to the ImageNet ImageFolder root, then check assets:

```bash
cd ~/METRIC_TRANSFER_PARATERA/20260710_bootstrap
chmod +x scripts/check_step3_assets_20260711.sh scripts/run_unite_short_column_20260711.sh scripts/submit_flow_short_smoke_20260711.sh
DATA_PATH=/path/to/imagenet bash scripts/check_step3_assets_20260711.sh
```

Submit a 20-step continuation smoke:

```bash
DATA_PATH=/path/to/imagenet EXTRA_STEPS=20 bash scripts/submit_flow_short_smoke_20260711.sh
```

Watch logs:

```bash
squeue -u scx7f0e
ls -lt logs | head
tail -120 logs/unite-short-col-*.out
tail -120 logs/unite-short-col-*.err
```

Before full ImageNet is available, continue with code preparation:

```bash
cd ~/METRIC_TRANSFER_PARATERA/20260710_bootstrap/src/Metric-Transfer-Method
PYTHONPATH=src python scripts/tests/test_distribution_losses.py
```

This checks that the differentiable FD/KID/MMD objectives have gradients.
