# Metric Transfer Method

This repo contains the research code and documents for Metric Transfer for differentiable generative objectives.

The original UNITE codebase is treated as an external dependency.

Expected external path on server:

`ash
export UNITE_ROOT=/path/to/UNITE-tokenization-generation
`

This repo should contain:
- metric transfer documents
- diagnostic scripts
- training/evaluation wrappers
- configs for short transfer-matrix experiments

This repo should not contain:
- ImageNet
- checkpoints
- generated images
- feature-stat npz files
- wandb logs
