# UNITE Code Migration

These scripts move only the UNITE codebase from the old server to Paratera.
They intentionally exclude datasets, checkpoints, outputs, generated images,
wandb logs, and feature/stat files.

Old server package command:

```bash
bash package_unite_code_old_server.sh \
  /mnt/nvme-fast/wkr/UNITE-tokenization-generation \
  ~/unite_migration_packages
```

Upload the generated `unite_code_*.tar.gz` to:

```bash
~/METRIC_TRANSFER_PARATERA/20260710_bootstrap
```

On Paratera:

```bash
cd ~/METRIC_TRANSFER_PARATERA/20260710_bootstrap
bash src/Metric-Transfer-Method/scripts/migration/install_unite_code_new_server.sh unite_code_*.tar.gz
bash src/Metric-Transfer-Method/scripts/paratera/check_unite_imports_20260711.sh
```

