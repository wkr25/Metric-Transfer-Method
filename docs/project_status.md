# Project Status

Current direction: Metric Transfer for Differentiable Generative Objectives.

Core idea:
- A metric used as a training loss should not be the only evaluator.
- We evaluate whether optimizing one differentiable metric improves other held-out metrics.
- The main artifact is a transfer matrix between training losses and evaluation metrics.

Old UNITE + FD result:
- Previous implementation used latent random-projection FD, not true Inception-FD/DINO-FD/CLIP-FD.
- FD-Loss already supports multi-representation FD, so simple multi-FD combination is not enough as novelty.

Current priority:
1. Build clean code repo.
2. Prepare new server environment.
3. Run minimal transfer-matrix diagnostic.
4. Decide whether metric-transfer evidence is strong enough for AAAI submission.
