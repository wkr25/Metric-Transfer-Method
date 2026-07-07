# 当前进度备忘：Cross-Representation Agreement Gated FD

更新时间：2026-07-06

## 1. 当前研究判断

我们原本想做：

```text
多个 loss / 多个 FD-family 指标方向一致时才更新。
```

进一步讨论后，发现 FD-Loss 论文已经覆盖了多 representation FD：

```text
Inception-FD
DINO-FD
CLIP-FD
MAE-FD
SigLIP-FD
以及它们的加权组合
```

因此，单纯提出“多 FD loss 结合”已经不是新贡献。

当前方案如果继续做，必须聚焦在：

```text
FD-Loss 是 multi-representation additive optimization；
我们研究的是 cross-representation gradient agreement / conflict filtering。
```

也就是说：

```text
FD-Loss: L = FD_inception + FD_dino + FD_clip + ...
Ours:    L = flow + 0.2 * gate(DINO, CLIP) * FD_inception
```

其中 DINO/CLIP 不直接作为 additive loss，而是作为 witness/gate 判断 Inception-FD 当前更新方向是否可信。

## 2. 当前暂定主方案

方法名暂定：

```text
Cross-Representation Agreement Gated FD
```

核心公式：

```text
L_total = L_flow + 0.2 * stop_grad(gate) * L_inception_fd
```

gate：

```text
g_I = d L_inception_fd / d x_hat
g_D = d L_dino_fd      / d x_hat
g_C = d L_clip_fd      / d x_hat

agreement = 0.5 * [cos(g_I, g_D) + cos(g_I, g_C)]
rho       = p80(null_agreement)
gate      = sigmoid((agreement - rho) / tau)
```

已定原则：

```text
1. h 选 generated image x_hat，不选 latent projector。
2. Inception/DINO/CLIP 使用真实 frozen image encoder。
3. encoder 参数冻结，但不能 no_grad，因为梯度要回传到 x_hat。
4. DINO/CLIP 只做 gate，不直接加入 L_total。
5. fd weight 先用 0.2，对齐之前 FD-w0.2 设定。
6. 使用 soft gate，不用 hard gate。
7. rho 使用 shuffled-batch null agreement 的 80% 分位数。
8. 必须记录 gate/cos/null/effective weight 等统计，方便后续调参。
```

## 3. 为什么必须先做 diagnostic

在知道 FD-Loss 已经做 multi-representation FD 后，这个 gate 方案只有在以下现象存在时才有研究价值：

```text
1. Inception-FD / DINO-FD / CLIP-FD 之间确实存在梯度冲突。
2. naive additive multi-FD 可能把冲突方向也加入训练。
3. gate 能过滤掉一部分没有跨表征支持的更新。
```

所以 diagnostic 的目标不是训练，而是判断：

```text
same-batch agreement 是否明显高于 shuffled null；
cos 是否存在冲突；
gate 是否既不是长期接近 0，也不是长期接近 1。
```

如果 diagnostic 显示：

```text
agreement 与 null 基本重合；
或者 gate_mean 接近 0；
或者所有 representation 梯度本来就高度一致；
```

则该方向应及时止损。

## 4. 当前已生成的本地文件

桌面 diagnostic 包：

```text
C:\Users\Hp\Desktop\gated_fd_diagnostic_package
```

包含：

```text
README.md
COPY_FROM_OLD_SERVER.md
requirements.txt
scripts/metric_encoders.py
scripts/compute_real_feature_stats.py
scripts/gated_fd_diagnostic.py
scripts/verify_npz_stats.py
scripts/run_diagnostic_example.sh
```

另有单张图片生成脚本：

```text
C:\Users\Hp\Desktop\generate_unite_diag_images.py
```

用途：

```text
读取 UNITE checkpoint，生成单张 PNG 图片，而不是 grid。
```

## 5. 服务器状态和数据状态

旧服务器：

```text
wkr@166.111.72.98
/mnt/nvme-fast/wkr/UNITE-tokenization-generation
```

当前发现：

```text
1. 旧服务器 GPU 暂时不能用。
2. 旧服务器 outputs/results 里找到的是 grid 图，不是单张 generated images。
3. grid 图不能用于 diagnostic，因为 encoder 会看到拼图而不是单张 ImageNet 样本。
4. 如果要做 diagnostic，需要在新服务器重新生成单张 PNG/JPEG。
```

旧服务器上查到的图片主要是：

```text
outputs/eval_grids/.../grid_seed*.png
outputs/eval_fid_multiseed/.../grid_seed*.png
```

这些不适合 diagnostic。

## 6. FD-Loss 论文代码给我们的启发

FD-Loss 不是用 latent projector 近似 DINO/CLIP。

它使用：

```text
generated image -> frozen representation encoder -> feature -> FD loss
```

并通过以下方式控成本：

```text
1. real feature mean/covariance 离线预计算；
2. generated feature population 用 queue 或 EMA；
3. 历史 generated features detach，只有当前 batch 有梯度；
4. covariance sqrt 项用 eigvalsh 加速；
5. 支持多 representation judge。
```

这说明如果我们继续做 gated FD，最严谨的路线也是用真实 frozen encoders，而不是训练 latent projector。

## 7. 当前风险判断

该方向风险较高：

```text
1. FD-Loss 已经做了 multi-representation FD，gate 的创新空间变窄。
2. 如果 multi-FD 梯度本来一致，gate 没有必要。
3. 如果梯度冲突很随机，gate 也可能没有有效训练信号。
4. 真实 encoder backward 成本高。
5. 如果 gated 结果只是有效降低 FD 权重，需要 matched fixed-weight baseline 才能证明不是简单降权。
```

所以该方向当前定位应是：

```text
先做 diagnostic；
只有发现明显 gradient conflict / agreement structure 后，才考虑训练。
```

## 8. 如果继续该方向，下一步

最小步骤：

```text
1. 在新服务器上传 gated_fd_diagnostic_package。
2. 上传 generate_unite_diag_images.py。
3. 使用 clean checkpoint 生成 1k-5k 单张 PNG。
4. 用 compute_real_feature_stats.py 计算 Inception/DINO/CLIP real stats。
5. 跑 gated_fd_diagnostic.py。
6. 检查 summary JSON。
```

重点看：

```text
cos_id_mean
cos_ic_mean
cos_id_pos_frac_mean
cos_ic_pos_frac_mean
agreement_mean
null_agreement_mean
gate_mean
effective_fd_weight_mean
```

## 9. 如果该方向做不出来，可能转向

待进一步讨论。初步候选：

```text
1. 不做新训练方法，改做 FD-Loss / multi-representation FD 的系统诊断与失败模式分析。
2. 从 gated training 转向 representation conflict benchmark：分析不同 FD representations 何时一致、何时冲突。
3. 做 class-conditional / per-class FD 诊断，找出哪些 ImageNet 类导致 FD 收益不泛化。
4. 做 cheap held-out evaluation toolkit，而不是训练 loss。
5. 回到 UNITE tokenization/generation 本身，做更贴近模型结构的改进。
```

