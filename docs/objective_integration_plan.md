# Objective Integration Plan

Current code provides the differentiable distribution losses independently of
UNITE:

- `frechet_distance_from_features`
- `frechet_distance_to_stats`
- `polynomial_mmd2` for KID-style training
- `rbf_mmd2`
- `FrozenFeatureDistributionLoss`

The next UNITE integration should be staged:

1. Keep `flow_continuation` as the control column.
2. Add one image-feature objective at a time.
3. Decode predicted latents `x_pred` to images only for the selected objective.
4. Use frozen feature encoders and frozen real stats.
5. Log every objective separately:

```text
loss/metric_transfer/inception_fd
loss/metric_transfer/inception_kid
loss/metric_transfer/dino_fd
loss/metric_transfer/total
```

Do not train feature projectors inside the objective. If a latent-to-feature
projector is later used for speed, treat it as a separate frozen approximation
experiment and report it separately.

Minimum columns:

```text
flow_continuation
inception_fd
inception_kid
dino_fd
```

The short-run transfer matrix should use the same baseline checkpoint, same
data path, same seeds, same extra optimizer steps, and the same generation
protocol for every column.

