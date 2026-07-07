# Metric Transfer for Differentiable Generative Objectives

更新时间：2026-07-06

本文档记录当前新的研究方向。核心目标是避免继续围绕旧的 gated FD 方案小修小补，而是把问题提升为：

```text
可微生成指标可以作为训练目标；
但一旦某个指标被用于训练，它就不再是独立评价指标。
因此我们需要研究：一个可微指标作为 loss 后，其收益能否迁移到其它 held-out 指标？
```

暂定方向名：

```text
Metric Transfer for Differentiable Generative Objectives
```

或：

```text
Transfer-Guided Metric Training
```

---

## 1. 背景与动机

### 1.1 从 FD loss 出发

FID 可以理解为：

```text
Inception feature space 中 real/generated 两组特征分布的 Frechet Distance。
```

FD-Loss 进一步说明：

```text
只要图像质量指标可以写成可微的分布距离，
它就可以直接变成生成模型训练 loss。
```

FD-Loss 已经支持多种 representation FD：

```text
Inception-FD
DINO-FD
CLIP-FD
MAE-FD
SigLIP-FD
ConvNeXt-FD
```

也支持多 representation additive combination：

```text
L = w_1 FD_inception + w_2 FD_dino + w_3 FD_clip + ...
```

因此，单纯说“我们也把多个 FD loss 结合起来”不是足够新的贡献。

### 1.2 当前核心问题

当一个指标被直接作为训练目标优化后，它作为评价指标就不再独立。

例如：

```text
Train with Inception-FD
then report Inception-FID improvement
```

这个结论本身有偏，因为评价指标正是训练目标的一部分。

更合理的问题应该是：

```text
Train with metric A,
then evaluate with metrics B/C/D that were not optimized.
```

也就是关注：

```text
cross-metric transfer
```

而不是只关注：

```text
self-metric improvement
```

---

## 2. 和 FD-Loss 的关系

### 2.1 FD-Loss 已经做过什么

从本地 FD-Loss repo 检查到，它已经覆盖：

```text
1. 多 representation FD loss。
2. 单 backbone FD ablation。
3. 多 backbone FD additive combination。
4. queue size ablation。
5. EMA beta ablation。
6. 多模型规模实验。
7. FDr6：多个 representation raw FD 归一化后取平均。
```

相关脚本：

```text
scripts/table_1c_backbone_single.sh
scripts/table_1c_backbone_combo.sh
scripts/table_3_pMF.sh
scripts/table_3_iMF.sh
scripts/table_3_JiT.sh
```

其训练逻辑可以概括为：

```python
loss = 0
for judge in representation_judges:
    feature = frozen_encoder(generated_image)
    fd = FD(feature, real_stats_for_this_encoder)
    loss += weight_j * fd
```

### 2.2 FD-Loss 没有明显覆盖的东西

目前没有看到它系统研究：

```text
1. train metric 与 eval metric 的显式分离。
2. diagonal self-gain 与 off-diagonal held-out gain。
3. metric transfer matrix。
4. metric trainability。
5. self-vs-heldout overoptimization gap。
6. 用 transfer matrix 反推 loss 权重。
7. 用 transfer matrix 设计 curriculum。
8. 用 held-out transfer 做 early stopping。
9. FD-family 之外的可微评价指标作为训练目标后的迁移性。
```

因此我们的差异化不应是：

```text
更多 FD loss
```

而应是：

```text
可微指标作为训练目标后的跨指标迁移分析，以及基于迁移矩阵的训练决策。
```

---

## 3. 核心概念：Metric Transfer Matrix

### 3.1 指标集合

候选训练指标：

```text
L_1 = Inception-FD
L_2 = DINO-FD
L_3 = CLIP-FD / SigLIP-FD
L_4 = KID / MMD
L_5 = CMMD
L_6 = Soft coverage / soft recall
```

候选评价指标：

```text
E_1 = Inception-FID / Inception-FD
E_2 = DINO-FD
E_3 = CLIP-FD / SigLIP-FD
E_4 = KID / MMD
E_5 = DINO-PR / feature precision-recall
E_6 = MAE-FD
E_7 = class-conditional metrics
```

注意：

```text
如果某个指标 L_j 被用于训练，
那么同源评价指标 E_j 不能作为主要质量证据。
```

例如：

```text
Train Inception-FD -> FID improvement 只是 self-gain。
真正重要的是 DINO/CLIP/KID/PR 等 held-out metrics 是否改善。
```

### 3.2 矩阵定义

设模型参数为：

```text
theta
```

评价指标向量：

```text
E(theta) = [E_1(theta), E_2(theta), ..., E_m(theta)]
```

候选训练 loss：

```text
L_1, L_2, ..., L_n
```

从同一个 checkpoint `theta_0` 出发，用训练 loss `L_j` 做短程训练：

```text
theta_j' = Train(theta_0, L_j, K steps)
```

定义 transfer matrix：

```text
T_{i,j} = normalized_improvement(E_i(theta_0), E_i(theta_j'))
```

其中：

```text
i = evaluation metric index
j = training loss index
```

如果评价指标越低越好，可以定义：

```text
T_{i,j} = [E_i(theta_0) - E_i(theta_j')] / scale_i
```

`scale_i` 可以是：

```text
1. baseline value E_i(theta_0)
2. real-real noise floor
3. validation-set normalizer
4. across-run standard deviation
```

正值表示该评价指标改善，负值表示退化。

### 3.3 矩阵含义

第 `j` 列：

```text
v_j = T[:, j]
```

表示：

```text
选择训练 loss L_j 后，整个评价指标系统如何响应。
```

这不是普通结果表，而是一个局部训练响应模型：

```text
Metric Response Matrix
```

或：

```text
Cross-Metric Transfer Matrix
```

---

## 4. 更深的数学解释

### 4.1 Transfer matrix 近似指标系统的 Jacobian 响应

用训练 loss `L_j` 做一个小步更新：

```text
theta' = theta - eta * grad_theta L_j(theta)
```

评价指标 `E_i` 的一阶变化：

```text
E_i(theta') - E_i(theta)
≈ - eta * <grad_theta E_i, grad_theta L_j>
```

因此：

```text
T_{i,j}
```

可以看成训练指标 `L_j` 的梯度方向对评价指标 `E_i` 的局部影响。

这意味着 transfer matrix 不是简单实验表格，而是在估计：

```text
不同可微训练指标对整个评价系统的局部响应。
```

### 4.2 Self direction vs shared quality direction

如果某个训练指标 `L_j` 只让自身指标改善：

```text
T_{j,j} 大
T_{i,j} 小或负，i != j
```

说明它可能主要沿着：

```text
metric-specific direction
```

如果某个训练指标能让多个 held-out metrics 同时改善：

```text
T_{i,j} 普遍为正，i != j
```

说明它更接近：

```text
shared quality direction
```

这可以帮助区分：

```text
真实质量提升
vs
指标特异性优化 / metric hacking
```

---

## 5. 可以定义的新量

### 5.1 Self Gain

训练指标自身改善：

```text
SelfGain(L_j) = T_{j,j}
```

如果 train metric 和 eval metric 不完全一一对应，可以定义同源指标集合：

```text
SelfGroup(j)
```

例如：

```text
Train Inception-FD -> Self eval = Inception-FID
Train DINO-FD -> Self eval = DINO-FD
Train KID -> Self eval = KID
```

### 5.2 Held-out Gain

未参与训练的评价指标平均改善：

```text
HeldoutGain(L_j) = mean_{i not in SelfGroup(j)} T_{i,j}
```

这个比 self gain 更重要。

一个好的训练指标应该是：

```text
HeldoutGain 高
```

而不只是：

```text
SelfGain 高
```

### 5.3 Overoptimization Gap

定义：

```text
OveroptimizationGap(L_j) = SelfGain(L_j) - HeldoutGain(L_j)
```

如果 gap 很大：

```text
该指标容易被定向优化，但收益不泛化。
```

### 5.4 Negative Transfer Count

定义：

```text
NegativeTransferCount(L_j) = count_i [T_{i,j} < -epsilon, i not in SelfGroup(j)]
```

表示用该指标训练后，有多少 held-out 指标变差。

### 5.5 Metric Trainability

定义：

```text
Trainability(L_j) = HeldoutGain(L_j) - alpha * NegativePenalty(L_j)
```

其中：

```text
NegativePenalty(L_j) = mean_i max(0, -T_{i,j})
```

这个量衡量：

```text
一个评价指标是否适合作为训练目标。
```

注意：

```text
适合作为评价指标
不等于
适合作为训练 loss
```

### 5.6 Metric Compatibility

每个训练指标对应一个 transfer vector：

```text
v_j = T[:, j]
```

定义两个训练指标的兼容性：

```text
Compat(j, k) = cosine(v_j, v_k)
```

如果：

```text
Compat(j, k) 高
```

说明两个 loss 对 held-out metrics 的影响类似，可能冗余。

如果：

```text
Compat(j, k) < 0
```

说明它们可能冲突。

由此可以构造：

```text
metric compatibility graph
```

节点是训练指标，边权是 transfer vector 相似度。

---

## 6. 用 Transfer Matrix 指导 loss 权重

### 6.1 问题

传统 multi-loss 训练：

```text
L(w) = lambda_1 L_1 + lambda_2 L_2 + ... + lambda_n L_n
```

通常依赖手调：

```text
lambda_1, lambda_2, ...
```

FD-Loss 的 multi-representation 组合也是 additive：

```text
L = sum_j w_j FD_j
```

但权重如何选，通常没有系统原则。

### 6.2 用矩阵预测组合响应

设：

```text
w >= 0
sum_j w_j = 1
```

组合 loss：

```text
L(w) = sum_j w_j L_j
```

短程响应可近似为：

```text
r(w) ≈ T w
```

其中：

```text
r_i(w)
```

表示评价指标 `E_i` 的预计改善。

### 6.3 基本优化目标

选择 `w` 最大化 held-out improvement：

```text
maximize_w    mean_{i in H} (T w)_i
subject to    w_j >= 0
              sum_j w_j = 1
```

其中 `H` 是 held-out evaluation metrics 集合。

### 6.4 加入负迁移约束

避免某些 held-out 指标被伤害：

```text
maximize_w    mean_{i in H} (T w)_i
subject to    (T w)_i >= -epsilon, for all i in H
              w_j >= 0
              sum_j w_j = 1
```

### 6.5 加入正则项

避免单一 loss 权重过大：

```text
maximize_w    mean(T_H w)
              - alpha * mean_i max(0, -(T_H w)_i)
              - beta * ||w||_2^2
subject to    w >= 0
              sum(w) = 1
```

这个可以称为：

```text
transfer-guided metric portfolio
```

意义：

```text
不是手动调 lambda，
而是根据短程跨指标迁移矩阵自动选择 loss 权重。
```

---

## 7. 用 Transfer Matrix 设计 Curriculum

### 7.1 Transfer matrix 是时间相关的

训练早期和后期，指标响应可能不同。

因此更准确地写作：

```text
T(t)
```

例如：

```text
T_0
T_1000
T_2000
T_5000
```

### 7.2 动态选择训练指标

每隔一段训练，重新做短程 probe，估计当前的 `T(t)`。

选择下一阶段训练指标：

```text
j_t = argmax_j Score(T(t)[:, j])
```

其中：

```text
Score = HeldoutGain - alpha * NegativePenalty
```

或者选择组合权重：

```text
w_t = argmax_w Objective(T(t) w)
```

### 7.3 训练顺序示例

如果发现：

```text
早期 DINO-FD 的 held-out transfer 高；
后期 Inception-FD 对传统 FID polishing 更有效；
KID 对 coverage 类指标更稳定；
```

则 curriculum 可能是：

```text
Stage 1: DINO-FD 或 KID/MMD，追求通用 held-out gain
Stage 2: multi-metric portfolio，平衡多个指标
Stage 3: 少量 Inception-FD polishing，但用 held-out metrics 控制停止
```

这个训练顺序不是拍脑袋，而是由 `T(t)` 决定。

---

## 8. 用 Held-out Transfer 做 Early Stopping

### 8.1 问题

如果用 `L_j` 训练，训练指标自身通常会持续变好：

```text
SelfGain 持续上升
```

但 held-out metrics 可能：

```text
先变好，后停止，甚至变差
```

这就是 metric overoptimization。

### 8.2 监控量

随训练步数记录：

```text
SelfGain_j(t)
HeldoutGain_j(t)
OveroptimizationGap_j(t)
```

其中：

```text
OveroptimizationGap_j(t) = SelfGain_j(t) - HeldoutGain_j(t)
```

### 8.3 停止或切换规则

可以定义：

```text
stop L_j if d HeldoutGain_j(t) / dt < delta
```

或：

```text
switch loss if OveroptimizationGap_j(t) > gamma
```

更实际的离散版本：

```text
如果连续两个 evaluation checkpoint 中：
1. self metric 继续改善；
2. held-out average 不再改善；
则停止当前 metric 或切换到另一个 metric。
```

意义：

```text
不要在训练指标最优点停止；
而应在 held-out transfer 开始下降前停止。
```

---

## 9. 非 FD 指标的必要性

如果只做 FD-family：

```text
Inception-FD
DINO-FD
CLIP-FD
MAE-FD
SigLIP-FD
```

容易被 FD-Loss 覆盖。

因此需要将非 FD-family 的可微指标纳入 train/eval matrix。

### 9.1 KID / MMD

KID 本质上是 MMD：

```text
MMD^2(P, Q) =
E[k(x, x')] + E[k(y, y')] - 2E[k(x, y)]
```

与 FD 区别：

```text
FD 只匹配 Gaussian mean + covariance；
MMD/KID 通过 kernel mean embedding 比较分布；
不完全依赖 Gaussian assumption。
```

KID/MMD 可以作为：

```text
non-FD differentiable training objective
```

也可以作为：

```text
held-out non-FD evaluation metric
```

### 9.2 CMMD

CMMD 也是非 FD 风格的分布距离，可作为候选。

注意：若训练使用 CMMD，则最终评价不能主要依赖 CMMD。

### 9.3 Soft coverage / soft recall

传统 precision/recall 通常基于 hard nearest neighbor，不适合作为训练 loss。

可以用 softmin / kernel coverage 近似：

```text
soft_precision_loss = mean_gen softmin_dist(gen_i, real_bank)
soft_recall_loss    = mean_real softmin_dist(real_j, gen_bank)
```

之前 soft PR 单独效果不理想，因此不适合作为当前主训练目标，但可以作为：

```text
held-out evaluation
或 coverage-family probe
```

### 9.4 Class-conditional metrics

ImageNet 是 class-conditional generation，全局指标可能掩盖类别失败。

可以考虑：

```text
per-class FD
per-class KID
worst-k class score
class-balanced held-out gain
```

这可作为后续扩展。

---

## 10. 最小实验计划

### 10.1 第一阶段：最小 transfer matrix

训练 runs：

```text
Run 0: Flow / clean baseline continuation
Run 1: Train Inception-FD
Run 2: Train DINO-FD
Run 3: Train KID/MMD
```

可选：

```text
Run 4: Train CLIP-FD or SigLIP-FD
Run 5: Train multi-FD additive baseline
```

每个从同一个 clean checkpoint 出发，训练：

```text
1k 或 2k steps
```

评价 checkpoint：

```text
step 0
final step
```

评价样本：

```text
先用 5k generated images
最终再对少数 checkpoint 跑 50k
```

评价指标：

```text
FID5k / Inception-FD
DINO-FD5k
CLIP-FD5k or SigLIP-FD5k
KID/MMD5k
DINO-PR5k
MAE-FD5k
```

目标：

```text
先证明 self-gain 与 held-out gain 可能不同。
```

### 10.2 第二阶段：时间动态

对关键训练指标保存：

```text
0 / 500 / 1000 / 2000 / 5000 steps
```

观察：

```text
self metric 是否持续改善；
held-out metrics 是否同步改善；
是否出现 overoptimization turning point。
```

### 10.3 第三阶段：transfer-guided weighting

用第一阶段得到的 `T` 求权重：

```text
w* = argmax_w mean(T_H w) - alpha * negative_penalty - beta * ||w||^2
```

然后训练：

```text
L = sum_j w*_j L_j
```

对比：

```text
1. best single metric
2. naive equal-weight multi-loss
3. FD-Loss style multi-FD additive
4. transfer-guided weights
```

### 10.4 第四阶段：curriculum / early stopping

如果时间允许：

```text
1. 早期 probe 得到 T(0)
2. 训练一段后重新 probe 得到 T(t)
3. 根据 T(t) 切换 loss 或更新权重
```

对比：

```text
fixed loss
fixed weighted combination
transfer-guided curriculum
```

---

## 11. 计算成本控制

关键原则：

```text
训练和评价解耦。
```

不要每步训练后跑所有 evaluation metrics。

训练阶段：

```text
每个 run 只优化一个或少数训练 loss。
```

评价阶段：

```text
只在少数 checkpoint 上离线统一评价。
```

降低成本方法：

```text
1. real stats / real features 预计算一次。
2. 同一 checkpoint 只生成一次图片，多指标共用。
3. 保存 generated features，避免重复 encoder forward。
4. 先做 5k eval，最终少数 checkpoint 才做 50k。
5. 每个训练 run 先短程 1k/2k steps。
6. 优先复用 FD-Loss 的 queue/EMA/eigvalsh 实现思想。
```

与 gated FD 相比，该方向训练成本更可控：

```text
gated FD 每步可能需要 Inception + DINO + CLIP 三个 encoder；
transfer matrix 中每个训练 run 通常只需要一个训练 loss encoder。
```

---

## 12. 可能的论文贡献

### 12.1 问题定义

提出：

```text
当评价指标变成训练目标后，self-metric improvement 不再是独立证据。
```

强调：

```text
可微指标训练需要 held-out metric evaluation。
```

### 12.2 Cross-Metric Transfer Matrix

提出：

```text
Train metric A -> Eval metric B
```

的矩阵化分析。

重点关注：

```text
off-diagonal transfer
```

而不是 diagonal self gain。

### 12.3 Metric Trainability

提出：

```text
一个指标是否适合作为训练目标，
应由 held-out transfer 决定，而不是它自身能否被优化。
```

### 12.4 Transfer-guided training

利用矩阵：

```text
1. 选择训练 loss。
2. 设计 loss 权重。
3. 判断指标冗余/冲突。
4. 设计 curriculum。
5. 做 early stopping。
```

### 12.5 非 FD 指标纳入

将 KID/MMD/CMMD/coverage metrics 纳入可微训练指标与 held-out evaluation。

这能与 FD-Loss 拉开差异：

```text
FD-Loss 主要研究 representation FD；
我们研究更广义的 differentiable metric objectives 及其 cross-metric transfer。
```

---

## 13. 主要风险

### 13.1 工作量风险

需要多个 train runs 和多个 evaluation metrics。

缓解：

```text
先做最小矩阵：
Flow / Inception-FD / DINO-FD / KID
```

### 13.2 结果风险

可能所有指标都高度相关，off-diagonal transfer 很强。

这时 overoptimization 故事弱，但仍可转向：

```text
哪些指标最具 trainability；
如何用矩阵指导权重。
```

### 13.3 与 FD-Loss 重叠风险

如果只做 FD-family，会高度重叠。

必须强调：

```text
1. train/eval metric separation
2. off-diagonal transfer
3. non-FD metrics
4. transfer-guided weighting/curriculum
```

### 13.4 评价指标可信度风险

如果 held-out metrics 也只是另一种 FD-family，独立性不够。

因此应加入：

```text
KID/MMD
DINO-PR
class-conditional/worst-class metrics
```

---

## 14. 当前建议的下一步

### 14.1 先确定最小实验矩阵

训练列：

```text
Flow baseline
Inception-FD
DINO-FD
KID/MMD
```

评价行：

```text
FID/Inception-FD
DINO-FD
CLIP-FD or SigLIP-FD
KID/MMD
DINO-PR
MAE-FD
```

### 14.2 先实现 KID/MMD training loss

这是和 FD-Loss 区分的关键。

如果 KID/MMD 只作为评价，不作为训练目标，方向 1 的融合不够强。

### 14.3 复用已有 infrastructure

优先借鉴 FD-Loss：

```text
frozen image encoders
precomputed real stats / real features
generated feature queue or EMA
eigvalsh for FD
```

### 14.4 先跑 1k/2k short probe

不要直接长训。

目标是快速得到：

```text
初版 transfer matrix
self-vs-heldout gap
是否存在明显 metric-specific optimization
```

---

## 15. 一句话总结

本方向的核心不是继续追求某个指标最低，而是研究：

```text
当可微评价指标成为训练目标后，
它对整个评价系统的影响是否能迁移。
```

最终目标是把“指标作为 loss”从经验选择，提升为：

```text
由 cross-metric transfer matrix 指导的训练目标选择、加权、curriculum 和 early stopping。
```

