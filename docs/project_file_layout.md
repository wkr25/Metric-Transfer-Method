# Project File Layout

Use one shared data/cache area and one dated experiment workspace.

```text
~/METRIC_TRANSFER_PARATERA/
  shared_data/
    imagenet/                         # one ImageFolder copy only
  shared_stats/
    inception_imagenet_train_stats.pt
    inception_imagenet_train_features.pt
    dino_imagenet_train_stats.pt
  shared_checkpoints/
    flow_0160000.pt
  20260710_bootstrap/
    src/
      Metric-Transfer-Method/
    external/
      UNITE-tokenization-generation/
    checkpoints/                      # symlink/copy of selected ckpts
    envs/
      metric-py39-cu116/
    logs/
    outputs/
      short_columns/
      generated_images/
      transfer_matrix/
    scripts/
```

Rules:

- Keep ImageNet in `shared_data/imagenet`; do not duplicate it per experiment.
- Keep large feature stats in `shared_stats`.
- Keep only selected baseline/final checkpoints in `shared_checkpoints`.
- Use dated workspaces for scripts, logs, generated samples, and short-run outputs.
- Treat `external/UNITE-tokenization-generation` as a dependency, not the main repo.

Current Step 3 goal:

```text
same baseline checkpoint
-> short training columns
-> unified generation/evaluation
-> transfer matrix
```

