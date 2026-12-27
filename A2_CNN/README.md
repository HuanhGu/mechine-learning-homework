# A2：卷积神经网络 CIFAR-10 图像分类

本项目围绕作业要求，使用 **PyTorch** 构建并系统评估卷积神经网络（CNN），完成 CIFAR-10 图像分类。内容覆盖必做任务（CNN 结构设计、Dropout 与 Normalization、交叉验证与超参数优化、训练与性能评估）以及三个附加题（模型性能优化、卷积核大小分析、CNN 问题分析与改进）。

**作业要求与实现对应关系：**

| 要求 | 实现 / 实验 | 代码与报告位置 |
| --- | --- | --- |
| 必做：CNN 网络结构设计 | 可配置 VGG 风格 `SimpleCNN`、残差网络 `ResNetCIFAR`（ResNet-18 及 width-32 轻量版） | `src/models.py`，第 4.1、6.1 节 |
| 必做：Dropout 与 Normalization | BatchNorm / GroupNorm / LayerNorm / InstanceNorm / 无归一化对照；Dropout 0.0/0.2/0.4 对照 | 第 4.2、6.2、6.3 节 |
| 必做：交叉验证与超参数优化 | 50,000 张训练集上的 5 折分层交叉验证；8 组配置控制搜索（优化器、学习率、Dropout、权重衰减、卷积核） | `scripts/run_cv_hpo.py`，第 6.5 节 |
| 必做：模型训练与性能评估 | 验证集选模型、官方测试集仅最终评估一次；准确率、损失、混淆矩阵、每类准确率、ECE、温度缩放 | `train.py`、`scripts/evaluate_final.py`，第 6、7 节 |
| 附加题一：模型性能优化 | 更深网络与 ResNet 残差连接；Dropout、权重衰减、Label Smoothing、Cutout、Mixup；3 种子模型集成 + TTA | 第 6.1、6.3、6.4、7 节 |
| 附加题二：卷积核大小分析 | 1×1 / 3×3 / 5×5 / 7×7 卷积核的性能、参数量、耗时、理论感受野；首层卷积核与特征图可视化 | `scripts/visualize_kernels.py`，第 6.4 节 |
| 附加题三：CNN 问题与改进 | 混淆矩阵、高置信度错误样本、置信度校准、图像损坏鲁棒性；对应改进方案与实验 | 第 8 节 |

## 1. 项目结构

```text
.
├── README.md
├── requirements.txt
├── train.py                         # 单次训练 / 验证 / 可选测试评估入口
├── src/
│   ├── data.py                      # CIFAR-10 加载、分层划分、K 折、归一化、增强
│   ├── models.py                    # SimpleCNN、ResNetCIFAR、归一化层工厂
│   ├── trainer.py                   # 训练循环、验证选模型、早停、检查点
│   ├── metrics.py                   # 混淆矩阵、每类准确率、ECE、温度缩放
│   ├── plots.py                     # 实验图表绘制
│   └── utils.py                     # 随机种子、JSON 读写
├── scripts/
│   ├── run_experiments.py           # 验证集消融实验（不含测试集）
│   ├── run_cv_hpo.py                # 5 折交叉验证 + 超参数搜索
│   ├── train_final.py               # 训练最终 ResNet-18(width 32) 的 3 个种子
│   ├── evaluate_final.py            # 单模型 / 集成评估、TTA、校准、测试图表
│   ├── evaluate_robustness.py       # 常见图像损坏下的鲁棒性评估
│   ├── visualize_kernels.py         # 卷积核 / 特征图可视化
│   └── summarize_results.py         # 汇总 CSV 表格与实验图表
├── tests/test_core.py               # 数据、模型、指标、调度器与训练闭环单元测试
├── results/                         # 实验 JSON、CSV 表格、图片、最终评估
├── checkpoints/                     # 模型检查点（gitignore）
├── logs/                            # 训练日志（gitignore）
└── data/                            # CIFAR-10 数据（gitignore）
```

## 2. 环境与运行

运行环境：Python 3.13、PyTorch 2.6.0+cu124、torchvision 0.21.0、NumPy 2.5.5、Matplotlib 3.11.2；GPU 为 NVIDIA GeForce RTX 4080 SUPER。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# 单元测试（18 passed）
pytest -q tests/test_core.py

# 验证集消融实验（测试集不参与）
python scripts/run_experiments.py --study all

# 5 折交叉验证与超参数搜索（只使用 50k 训练集）
python scripts/run_cv_hpo.py --study all

# 超参数搜索与交叉验证的候选定义
# 见 scripts/run_cv_hpo.py 中的 hpo_candidates()

# 训练最终 3 个种子（只用验证集选模型）
python scripts/train_final.py --seeds 0,1,2 --epochs 35

# 最终测试评估（单模型 / 集成、TTA、温度缩放、图表）
python scripts/evaluate_final.py \
  --checkpoints checkpoints/final_seed0.pt \
                checkpoints/final_seed1.pt \
                checkpoints/final_seed2.pt \
  --tta --evaluate-test \
  --output results/final/final_eval.json

# 汇总表格与图表
python scripts/summarize_results.py

# 卷积核 / 特征图可视化
python scripts/visualize_kernels.py

# 鲁棒性评估
python scripts/evaluate_robustness.py \
  --checkpoints checkpoints/aug_none.pt checkpoints/aug_cutout.pt checkpoints/aug_mixup.pt \
  --names no_aug cutout mixup
```

单个模型训练示例：

```bash
python train.py --arch simplecnn --augment basic --dropout 0.2 \
  --epochs 20 --lr-schedule cosine

python train.py --arch resnet18_w32 --optimizer sgd --lr 0.1 \
  --augment basic --mixup-alpha 0.2 --label-smoothing 0.1 \
  --lr-schedule cosine --warmup-epochs 2 --epochs 35
```

## 3. 数据划分与预处理

CIFAR-10 包含 50,000 张训练图像和 10,000 张测试图像，每张为 3×32×32 的 RGB 图像，共 10 类。

- **训练/验证/测试划分**：官方测试集完整保留，所有调参、交叉验证和模型选择都只使用训练数据。训练数据按类别分层抽样成 **45,000 训练 / 5,000 验证**（每类 500 张验证，划分种子 42），保证各类比例一致。
- **5 折交叉验证**：在完整 50,000 张训练图像上做分层 5 折（每折 40,000 训练 / 10,000 验证，每类验证 1,000 张），不使用测试集。
- **通道标准化**：按通道计算训练子集的均值与标准差（只在训练索引上统计，避免验证/测试信息泄漏），做 `(x - mean) / std`。预先把训练/验证/测试图像转为归一化后的 `float32` 张量，数据加载时只做增强，训练更快。
- **数据增强**：
  - `basic`：4 像素零填充后随机裁剪 32×32 + 随机水平翻转（p=0.5）。
  - `cutout`：在 `basic` 基础上随机遮挡 16×16 区域（填充归一化后的 0）。
  - `mixup`：在训练循环中以 `Beta(0.2, 0.2)` 混合两张图像及其标签。
- **类别不平衡**：CIFAR-10 本身每类 5,000 张训练样本，划分后保持均衡，无需额外重采样。

## 4. 模型与训练设计

### 4.1 网络结构

**SimpleCNN（VGG 风格基线）**

```text
输入 3×32×32
→ [Conv3×3 → Norm → ReLU] × blocks_per_stage → MaxPool2 → Dropout2d
→ 重复 3 个 stage（通道 32 → 64 → 128）
→ Global Average Pooling → Flatten → Dropout → Linear(128 → 10)
```

- 默认 `channels=(32,64,128)`、`blocks_per_stage=2`，共 6 个卷积层、**288,746** 个参数。
- 卷积核大小、每 stage 卷积层数、通道数、归一化类型、Dropout 都可配置，便于做消融与卷积核实验。
- 有归一化层时卷积不设 bias（由 Norm 的仿射变换负责平移）；无归一化时保留 bias。

**ResNetCIFAR（残差网络）**

```text
输入 3×32×32
→ Conv3×3(width) → Norm → ReLU
→ 4 个 stage，每 stage 由多个 BasicBlock 组成（stride 1,2,2,2）
   BasicBlock: Conv3×3 → Norm → ReLU → (Dropout2d) → Conv3×3 → Norm
               + shortcut(Identity 或 1×1 Conv+Norm) → ReLU
→ Global Average Pooling → Dropout → Linear(8×width → 10)
```

- `resnet18`：width=64，blocks=(2,2,2,2)，**11,173,962** 个参数。
- `resnet18_w32`：width=32，blocks=(2,2,2,2)，**2,797,610** 个参数；保留残差结构，同时显著降低计算量，作为最终多模型集成的骨干。
- `resnet34`：width=64，blocks=(3,4,6,3)；代码支持，但受共享 GPU 时间预算限制未纳入主实验表。

**参数初始化与归一化层**

- 卷积层采用 Kaiming 正态初始化（`fan_out`，ReLU 非线性），偏置初始化为 0。
- 归一化层支持：
  - `batch`：BatchNorm2d，按 batch 维度统计每通道均值/方差；
  - `group`：GroupNorm（8 组或可整除的组数）；
  - `layer`：GroupNorm(1, C)，等价于对每个样本的 (C,H,W) 做 LayerNorm；
  - `instance`：InstanceNorm2d；
  - `none`：Identity。
- 权重衰减只作用于卷积/线性层的权重，不作用于 Bias 和归一化层参数（标准实践）。

### 4.2 Dropout

- `SimpleCNN`：每个 stage 的 MaxPool 后使用 `Dropout2d(dropout)`，分类头前使用 `Dropout(dropout)`；训练时随机置零并按 `1/(1-p)` 缩放，评估时关闭。
- `ResNetCIFAR`：`BasicBlock` 内第一个卷积+BN+ReLU 后使用 `Dropout2d(dropout)`，分类头前再用 `Dropout(dropout)`。最终模型 dropout=0，依靠数据增强（随机裁剪/翻转 + Mixup）、Label Smoothing 与权重衰减做正则化（消融实验中单独验证 Dropout 的作用）。

### 4.3 优化与训练策略

- **优化器**：SGD（可选 Nesterov 动量）、Adam、AdamW。
- **学习率调度**：常数或余弦退火；余弦调度可选线性 warmup（最终模型使用 2 epochs），从 `lr` 余弦衰减到 `lr_min=0`。
- **损失函数**：交叉熵；支持 Label Smoothing（最终模型用 0.1）和 Mixup（软标签混合）。
- **模型选择**：每个 epoch 在验证集上评估，保存验证准确率最高的参数；准确率并列时取验证损失更低者；可选 Early Stopping。
- **验证/测试损失**：统一使用普通交叉熵（不加 Label Smoothing），保证不同正则化配置之间可比。
- **测试集隔离**：所有消融、HPO、交叉验证 `evaluate_test=False`；官方测试集仅在模型确定后的最终评估、误差分析与鲁棒性分析中读取（`evaluate_final.py --evaluate-test`、`evaluate_robustness.py`），不参与任何模型选择。
- **可复现性**：固定 Python / NumPy / PyTorch / CUDA 随机种子，启用 cuDNN deterministic，DataLoader 使用带种子的 generator 与 worker 初始化函数。

## 5. 单元测试与实现验证

`tests/test_core.py` 共 **18 项测试全部通过**（`18 passed`）：

- 分层训练/验证划分的类别比例与索引互斥；
- 5 折分层交叉验证的覆盖性与每折类别比例；
- 归一化统计量只在训练子集上计算；
- 数据增强输出的形状、Cutout 零区域与固定种子可复现性；
- SimpleCNN 在 1/3/5/7 卷积核、5 种归一化方式下的前向输出形状与有限性；
- ResNetCIFAR 前向形状、ResNet-18/w32/34 参数量关系；
- 余弦调度 + warmup 的学习率端点与单调性；
- 混淆矩阵、ECE、温度缩放降低 NLL；
- 极小合成数据上的训练闭环、检查点读写、测试评估；
- Mixup + Label Smoothing + Cutout + GroupNorm + AdamW 组合路径。

```bash
pytest -q tests/test_core.py
# 18 passed
```

## 6. 验证集实验

除特别说明外：所有实验均为单随机种子 `seed=0`，只报告验证集结果；表中时间为当前（共享）GPU 环境下的实测训练时间，用于相对比较，受系统负载影响。

### 6.1 网络深度与残差结构（附加题一）

固定 AdamW (`lr=1e-3`, `weight_decay=5e-4`)、basic 增强、余弦退火、20 epochs、batch 128，比较不同深度/架构：

| 模型 | 3×3 卷积层数 | 参数量 | 最佳 epoch | 验证准确率 | 验证损失 | 训练时间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SimpleCNN 1 block/stage | 3 | 94,762 | 19 | 75.98% | 0.6979 | 41.3 s |
| SimpleCNN 2 blocks/stage | 6 | 288,746 | 19 | 86.42% | 0.4214 | 48.5 s |
| ResNet-18 (width 32) | 17 | 2,797,610 | 19 | 90.08% | 0.3254 | 154.2 s |
| ResNet-18 (width 64) | 17 | 11,173,962 | 20 | **91.32%** | **0.3058** | 403.6 s |

![网络结构对比](results/figures/architecture_comparison.png)

![训练曲线](results/figures/training_curves_architecture.png)

- 将 SimpleCNN 每个 stage 从 1 个卷积块加深到 2 个，验证准确率提升 **10.44 个百分点**（75.98% → 86.42%），说明增加非线性深度能显著提升表达能力。
- 在参数量只有约 1/3（2.80M vs 11.17M）的情况下，ResNet-18(width 32) 达到 90.08%；完整 ResNet-18 达到 91.32%。残差连接与 BatchNorm 使更深的网络可稳定优化。
- 参数量增大带来的收益递减：ResNet-18(width 64) 参数量是 width 32 的 4 倍，验证准确率只高 1.24 个百分点；因此最终集成选用更轻量的 width-32 版本，在 GPU 预算内训练多个种子。

### 6.2 Normalization 对比（必做）

固定 SimpleCNN、Dropout=0.2、Adam (`lr=1e-3`, `weight_decay=1e-4`)、常数学习率、basic 增强、20 epochs：

| 归一化方式 | 参数量 | 最佳 epoch | 验证准确率 | 验证损失 |
| --- | ---: | ---: | ---: | ---: |
| BatchNorm | 288,746 | 18 | **81.54%** | **0.5336** |
| 无归一化 | 288,298 | 18 | 79.82% | 0.5781 |
| GroupNorm (8 组) | 288,746 | 20 | 78.20% | 0.6150 |
| LayerNorm (GroupNorm 1 组) | 288,746 | 20 | 77.88% | 0.6262 |

![Normalization 对比](results/figures/normalization_comparison.png)

![Normalization 训练曲线](results/figures/training_curves_normalization.png)

- BatchNorm 的验证准确率最高（81.54%），验证损失最低；它利用 batch 内统计量，使每层输入分布稳定，允许较大学习率并加速收敛。
- GroupNorm / LayerNorm 不依赖 batch 统计，但在固定 20 epochs 预算下收敛更慢、准确率低约 3.3–3.7 个百分点。
- 无归一化在 Adam 下仍能训练到 79.82%，但明显低于 BatchNorm；没有归一化时卷积层需要额外 bias，参数量也略有不同。
- BatchNorm 在训练和推理时行为不同（推理使用滑动统计量），本项目严格使用 `model.train()/model.eval()` 切换。

### 6.3 Dropout 对比（必做）

固定 SimpleCNN、BatchNorm、Adam (`lr=1e-3`, `weight_decay=1e-4`)、**不使用数据增强**、常数学习率、35 epochs，观察过拟合与 Dropout 的关系：

| 配置 | 参数量 | 最佳 epoch | 验证准确率 | 验证损失 | 末轮训练准确率 | 末轮泛化差距 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dropout 0.0 | 288,746 | 11 | 81.88% | 0.5556 | 98.36% | +21.80 pp |
| Dropout 0.2 | 288,746 | 32 | **84.50%** | **0.4523** | 86.35% | +2.35 pp |
| Dropout 0.4 | 288,746 | 34 | 77.34% | 0.6539 | 72.29% | -4.51 pp |

![Dropout 对比](results/figures/dropout_comparison.png)

![Dropout 训练曲线](results/figures/training_curves_dropout.png)

![Dropout 泛化差距](results/figures/dropout_gap.png)

- 无 Dropout 时训练准确率最终达到 98.36%，但验证准确率在第 11 epoch 达到 81.88% 后开始回落（末轮 76.56%），末轮训练/验证差距达 21.80 个百分点，是典型过拟合。
- Dropout 0.2 将最佳验证准确率提高 **2.62 个百分点**（84.50% vs 81.88%），验证损失从 0.5556 降到 0.4523，末轮训练/验证差距缩小到 2.35 个百分点。
- Dropout 0.4 正则化过强，验证准确率下降到 77.34%；且训练模式下随机丢弃使末轮训练准确率低于验证准确率（差距为负），说明模型欠拟合。Dropout 强度需要与训练轮数和数据增强强度匹配。
- 表中的“末轮泛化差距”定义为 `末轮训练准确率 - 末轮验证准确率`（训练准确率在 Dropout 开启的训练模式下统计）；它只用于辅助观察过拟合，模型选择以最佳验证准确率为准。

### 6.4 卷积核大小分析（附加题二）

固定 SimpleCNN（2 blocks/stage、3 个 stage、Dropout=0.2、BatchNorm）、Adam (`lr=1e-3`, `weight_decay=1e-4`)、basic 增强、25 epochs，仅改变所有卷积层的卷积核大小：

| 卷积核 | 理论感受野 | 参数量 | 最佳 epoch | 验证准确率 | 验证损失 | 训练时间 | 首层激活稀疏度 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1×1 | 8 | 34,026 | 15 | 40.32% | 1.6945 | 13.6 s | 0.486 |
| 3×3 | 36 | 288,746 | 25 | 83.50% | 0.4680 | 23.0 s | 0.488 |
| 5×5 | 64 | 798,186 | 25 | **85.82%** | **0.4156** | 39.1 s | 0.527 |
| 7×7 | 92 | 1,562,346 | 24 | 84.06% | 0.4483 | 60.9 s | 0.539 |

![卷积核分析](results/figures/kernel_size_analysis.png)

![卷积核训练曲线](results/figures/training_curves_kernel_size.png)

![首层卷积核](results/figures/kernel_filters.png)

![特征图 - airplane](results/figures/kernel_feature_maps_airplane.png)

![特征图 - automobile](results/figures/kernel_feature_maps_automobile.png)

**性能分析：**

- **1×1 卷积**无法利用局部空间邻域，每个输出像素只做逐像素通道混合；在同一深度下验证准确率仅 40.32%，说明局部感受野是图像卷积的关键。其参数量仅 34k，计算也最快。
- **3×3 卷积**在准确率（83.50%）与参数量（289k）之间取得很好平衡。
- **5×5 卷积**达到最高验证准确率 85.82%，比 3×3 高 2.32 个百分点；更大的卷积核在首层就能覆盖更大的结构（如机翼、车轮轮廓），参数量为 798k，训练时间约 1.7 倍。
- **7×7 卷积**参数量增至 1.56M（约为 3×3 的 5.4 倍），验证准确率反而降到 84.06%。过大的卷积核引入过多参数、优化更困难且在小图像（32×32）上接近空间极限，收益递减并开始过拟合。
- 理论感受野随卷积核显著增大（8 → 36 → 64 → 92），但输入只有 32×32，k=5/7 时感受野已覆盖甚至超过整幅图像，因此收益主要来自局部建模能力而非理论感受野的无限增大。

**特征可视化分析：**

- `kernel_filters.png` 展示每个卷积核大小下前 16 个首层 RGB 卷积核（按每个卷积核 min-max 归一化）。k=1 的卷积核等价于 1×1 的颜色变换/通道混合（每个卷积核只有 3 个 RGB 权重）；k=3/5/7 的卷积核空间结构更丰富，可观察到边缘、色块、纹理等模式。
- `kernel_feature_maps_*.png` 对同一张测试图像，提取首层 ReLU 后响应空间方差最大的 8 个通道：
  - k=1 的响应多为与原图位置对齐的颜色块/亮度区域，缺乏局部边缘提取能力；
  - k=3 出现明显的水平/垂直边缘与轮廓响应（如机翼、机身轮廓）；
  - k=5/7 的响应更平滑、覆盖更完整的局部结构，但通道间响应更冗余，稀疏度也从 0.488 增至 0.539（更多 ReLU 死亡/零响应），与 k=7 参数量过大、优化变难的现象一致。
- 综合准确率、参数量、训练成本与特征质量，3×3 是通用骨干的合理默认；若计算预算允许，5×5 可在浅层 CNN 中带来额外收益，而现代网络通常用堆叠 3×3 卷积以更少参数获得等效甚至更大感受野。

### 6.5 交叉验证与超参数优化（必做）

**超参数搜索**：固定 45,000/5,000 分层训练/验证划分，SimpleCNN 训练 15 epochs、余弦退火、basic 增强；共评估 8 组配置，覆盖优化器（Adam / AdamW / SGD）、学习率（1e-3, 0.05, 0.1）、Dropout（0.0/0.2）、权重衰减（1e-4/5e-4/1e-3）与卷积核（3/5）。按验证准确率选最优（准确率相同取验证损失更低者）。完整结果见 `results/tables/hpo.csv`。

| 排名 | 配置 | 优化器 | 学习率 | Dropout | Weight Decay | 卷积核 | 验证准确率 | 验证损失 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | trial_07 | SGD | 0.1 | 0.0 | 5e-4 | 3 | **87.98%** | **0.3578** |
| 2 | trial_04 | AdamW | 1e-3 | 0.0 | 5e-4 | 5 | 86.86% | 0.3915 |
| 3 | trial_02 | AdamW | 1e-3 | 0.0 | 5e-4 | 3 | 85.10% | 0.4514 |
| 4 | trial_01 | Adam | 1e-3 | 0.0 | 1e-4 | 3 | 85.06% | 0.4446 |
| 5 | trial_05 | AdamW | 1e-3 | 0.2 | 1e-3 | 5 | 82.00% | 0.5219 |
| 6 | trial_06 | SGD | 0.05 | 0.2 | 5e-4 | 3 | 79.84% | 0.5749 |
| 7 | baseline | Adam | 1e-3 | 0.2 | 1e-4 | 3 | 76.42% | 0.6585 |
| 8 | trial_03 | AdamW | 1e-3 | 0.2 | 5e-4 | 3 | 75.64% | 0.6804 |

![HPO 搜索](results/figures/hpo_search.png)

- HPO 最优配置为 **SGD（lr=0.1，Nesterov 动量 0.9）、Dropout=0、weight decay=5e-4、3×3 卷积核**，验证准确率 **87.98%**，比基线（Adam, lr=1e-3, Dropout=0.2, WD=1e-4, k=3）的 76.42% 高 **11.56 个百分点**。
- 在本轮“15 epochs + 余弦退火 + basic 增强”的短预算下，Dropout=0.0 的配置明显优于 Dropout=0.2：同一 AdamW 设置下（trial_02 vs trial_03）85.10% vs 75.64%；这与 6.3 节“无增强、35 epochs”下 Dropout=0.2 更优并不矛盾——Dropout、数据增强、训练轮数与学习率调度存在交互，短训练 + 增强 + 余弦退火时过强正则会导致欠拟合。
- 对比 trial_02（k=3，85.10%）与 trial_04（k=5，86.86%），在相同优化器/正则下 5×5 卷积核提升 1.76 个百分点，与 6.4 节卷积核消融的结论一致。
- SGD lr=0.1 在该设置下表现最好；余弦退火使较大学习率在后期平稳收敛，验证损失也最低（0.3578）。

**5 折分层交叉验证**：在完整 50,000 张训练图像上做 5 折（每折 40,000 训练 / 10,000 验证，分层抽样），比较基线配置（Adam, lr=1e-3, Dropout=0.2, WD=1e-4, k=3）与 HPO 最优配置；每折训练 15 epochs，余弦退火：

| 配置 | 各折验证准确率 | 平均准确率 | 标准差 | 平均验证损失 |
| --- | --- | ---: | ---: | ---: |
| 基线 SimpleCNN | 75.75 / 75.57 / 74.95 / 75.22 / 74.36% | 75.17% | 0.55 pp | 0.7039 ± 0.0117 |
| HPO 最优 | 87.20 / 87.49 / 86.46 / 87.14 / 87.75% | **87.21%** | 0.48 pp | **0.3772 ± 0.0154** |

![交叉验证](results/figures/cv_comparison.png)

![各折结果](results/figures/cv_folds.png)

- 5 折交叉验证中，HPO 最优配置的平均验证准确率为 **87.21% ± 0.48%**，比基线 **75.17% ± 0.55%** 高 **12.04 个百分点**，平均验证损失从 0.7039 降到 0.3772；五折结果均稳定提升，说明 HPO 找到的优化器/学习率/正则化组合不是单次划分的偶然。
- 交叉验证每折只用 40,000 张训练图像（少于 6.5 节 HPO 的 45,000），所以基线 CV 准确率（75.17%）低于单次验证划分的 76.42%，属于预期现象；交叉验证的价值在于提供更稳健的均值与标准差估计。
- 基线标准差 0.55 pp、最优配置 0.48 pp，折间波动较小；最终模型选择（ResNet-18 width 32）也是基于验证集结果，未使用测试集。

### 6.6 数据增强与正则化（附加题一 / 三）

固定 SimpleCNN（无 Dropout，避免与数据增强的正则化效果混淆）、AdamW (`lr=1e-3`, `weight_decay=5e-4`)、余弦退火、30 epochs：

| 配置 | 增强 | Label Smoothing | 最佳 epoch | 验证准确率 | 验证损失 |
| --- | --- | ---: | ---: | ---: | ---: |
| none | 无 | 0.0 | 22 | 84.46% | 0.6745 |
| basic | 随机裁剪 + 翻转 | 0.0 | 27 | 87.26% | **0.3914** |
| cutout | basic + Cutout 16×16 | 0.0 | 30 | 86.58% | 0.4048 |
| cutout_ls | basic + Cutout 16×16 | 0.1 | 29 | 86.52% | 0.4382 |
| mixup | basic + Mixup α=0.2 | 0.0 | 30 | **87.30%** | 0.4088 |

![数据增强对比](results/figures/augmentation_comparison.png)

![数据增强训练曲线](results/figures/training_curves_augmentation.png)

- 不使用增强时模型在训练集上达到 100% 准确率，最佳验证准确率 84.46%，验证损失 0.6745，过拟合明显。
- 最简单的 `basic`（4 像素随机裁剪 + 水平翻转）就将验证准确率提高到 **87.26%**（+2.80 个百分点），验证损失降至 0.3914；它与卷积的平移等变性互补，让模型见到位置/翻转变化，是性价比最高的增强。
- `cutout` 与 `cutout_ls` 在本实验的 30 epoch 预算下分别为 86.58% / 86.52%，略低于 basic：Cutout 遮挡 16×16 区域（约 25% 面积）配合只有 30 epochs 的训练，正则化偏强，模型尚未完全拟合增强后的数据。其价值更多体现在鲁棒性（见第 8 节：Cutout 模型在中心遮挡下测试准确率 69.89%，远高于无增强的 44.32%）。
- `mixup`（α=0.2）验证准确率最高（87.30%，与 basic 仅差 0.04 个百分点，基本持平），训练后期训练准确率最低（81.04%），说明其通过软标签混合持续提供正则化。`cutout_ls` 与 `cutout` 准确率几乎相同（86.52% vs 86.58%），说明 Label Smoothing 0.1 在该预算下基本不损失准确率。综合验证准确率与对平移/遮挡/颜色变化的鲁棒性，最终模型采用 **basic + Mixup + Label Smoothing 0.1**。
- 与 6.3 节对照可以看出：Dropout、Cutout、Mixup 等正则化手段的效果依赖训练轮数和基础配置，过强正则 + 短训练会导致欠拟合，需结合验证集选择。

## 7. 最终模型、模型集成与测试结果

### 7.1 最终配置

由第 6 节验证集实验选出最终配置：

| 项目 | 设置 |
| --- | --- |
| 骨干网络 | `ResNet-18 (width 32)`，2,797,610 参数 |
| 优化器 | SGD，`lr=0.1`，Nesterov 动量 0.9，weight decay `5e-4` |
| 正则化 | basic 增强（随机裁剪 + 翻转）+ Mixup（α=0.2）+ Label Smoothing 0.1；不使用 Dropout |
| 学习率调度 | 余弦退火，2 epoch 线性 warmup，`lr_min=0` |
| 训练轮数 | 35 epochs，batch size 128 |
| 随机种子 | 0, 1, 2（训练 3 个独立模型） |
| 推理 | 水平翻转 TTA；3 模型概率平均集成；温度缩放仅在验证集拟合 |
| 测试集使用 | 仅在最终评估阶段读取一次，不参与任何超参数或模型选择 |

选择 width-32 而非 width-64 的原因：6.1 节中 width-64 参数量是 width-32 的 4 倍（11.17M vs 2.80M），20 epochs 验证准确率只高 1.24 个百分点；width-32 在相同 GPU 预算下可训练 3 个种子并做集成/TTA，最终测试准确率反而更高。

### 7.2 单模型训练结果（验证集，无 TTA）

| 模型 | 最佳 epoch | 验证准确率 | 验证损失 | 训练时间 |
| --- | ---: | ---: | ---: | ---: |
| final_seed0 | 33 | 93.16% | 0.3724 | 98.6 s |
| final_seed1 | 34 | 93.34% | 0.3427 | 99.2 s |
| final_seed2 | 35 | 93.30% | 0.3673 | 98.6 s |

![最终训练曲线 - 准确率](results/figures/final_training_curves.png)

![最终训练曲线 - 损失](results/figures/final_training_curves_loss.png)

三个种子的训练曲线和最佳 epoch 接近（33–35），验证准确率在 93.16%–93.34% 之间，说明配置稳定。训练使用 Mixup，训练损失/准确率是在混合样本上统计的，因此训练准确率（约 86%–89%）低于干净验证准确率是正常现象。

### 7.3 模型集成、TTA 与测试集结果

所有单模型与集成在最终评估时使用水平翻转 TTA；下表同时列出未使用 TTA 的验证集集成结果作为对照（`results/final/final_val_notta.json`）。

| 模型 / 方法 | 参数量 | 验证准确率 (TTA) | 验证损失 | **测试准确率** | 测试损失 (NLL) | 测试 ECE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| final_seed0 (TTA) | 2,797,610 | 93.72% | 0.3606 | 93.04% | 0.3751 | 0.1630 |
| final_seed1 (TTA) | 2,797,610 | 93.90% | 0.3306 | 93.33% | 0.3388 | 0.1394 |
| final_seed2 (TTA) | 2,797,610 | 93.72% | 0.3532 | 93.67% | 0.3621 | 0.1646 |
| 3 模型集成 + TTA（未校准） | 8,392,830 | **94.22%** | **0.3367** | **94.10%** | 0.3465 | 0.1678 |
| 3 模型集成 + TTA + 温度缩放 (T=0.549) | 8,392,830 | 94.22% | 0.1795 | **94.10%** | **0.1923** | **0.0097** |

> 不加 TTA 时，3 模型集成的验证准确率为 93.90%；加入水平翻转 TTA 后为 94.22%（+0.32 pp）。最佳单模型测试准确率 93.67%，集成 + TTA 达到 **94.10%**（+0.43 pp）。验证准确率 94.22% 与测试准确率 94.10% 仅差 0.12 个百分点，说明验证集模型选择与测试集评估一致，没有明显的验证集过拟合或测试集泄漏。

**每类测试准确率：**

| 类别 | 准确率 | 类别 | 准确率 |
| --- | ---: | --- | ---: |
| airplane | 95.20% | dog | 90.70% |
| automobile | 98.00% | frog | 95.70% |
| bird | 92.60% | horse | 95.90% |
| cat | 86.50% | ship | 96.20% |
| deer | 94.90% | truck | 95.30% |

![测试集混淆矩阵](results/figures/final_confusion_matrix.png)

![每类测试准确率](results/figures/final_per_class_accuracy.png)

![测试集校准曲线](results/figures/final_calibration.png)

- 交通工具有很高准确率：automobile 98.00%、ship 96.20%、horse 95.90%、frog 95.70%、truck 95.30%、airplane 95.20%；动物中 cat 最低（86.50%），dog 90.70%、bird 92.60%。
- 主要混淆集中在语义/外观相似类别：cat↔dog（互混各约 6%）、truck↔automobile（各约 2%）、bird→airplane/ship、airplane↔ship、automobile→truck。
- 最终模型由于 Mixup + Label Smoothing 整体**欠自信**（测试平均置信度低于准确率），未校准 ECE=0.1678；在验证集上拟合温度 T=0.5492 后，测试 ECE 降至 **0.0097**，NLL 从 0.3465 降到 0.1923，准确率保持 94.10% 不变。温度缩放只做后处理，不需要重新训练。

## 8. 附加题三：CNN 的问题分析与改进

### 8.1 错误分析：模型错在哪里

最终集成在测试集上准确率 94.10%，错误率约 5.9%。结合混淆矩阵、每类准确率与高置信度错误样本（`results/figures/final_misclassified.png`）：

![最自信的测试错误](results/figures/final_misclassified.png)

1. **语义/外观相似类别混淆**：cat 与 dog 互相混淆约 6%；automobile 与 truck 各约 2%；bird 被误判为 airplane / ship，airplane 被误判为 ship。这些类别共享颜色、轮廓或背景（草地/天空/道路），仅靠局部纹理难以区分细粒度差异。
2. **小目标与低分辨率限制**：测试图像只有 32×32，高置信度错误样本中出现面积很小的飞机（被误判为 bird）、被截断/遮挡的车辆等；目标在图中占比小、边缘模糊时，局部卷积特征不足。
3. **背景/颜色偏置**：部分错误样本的预测类别与显著背景颜色相关（如蓝天上的白色物体被判为 bird/ship），模型仍依赖颜色与背景相关性，而不是完全依赖目标形状。
4. **全局平均池化与局部感受野**：CNN 的局部卷积擅长提取边缘/纹理，但对长距离部件关系（如车轮与车身的组合、动物的头/四肢）建模有限；GAP 虽提供一定平移不变性，也丢失了部分空间位置信息。
5. **高置信度错误**：虽然最终模型整体欠自信（ECE 高），最自信的一批错误样本置信度仍达到 81.7%–84.8%。校准只能修正整体概率尺度，不能修正错误排序；需要更好的特征或更强正则化/数据来减少这类错误。

### 8.2 置信度校准问题与温度缩放

第 7 节发现：Mixup + Label Smoothing 使模型输出整体偏保守（欠自信），测试集未校准 ECE=0.1678，但 NLL 仍有 0.3465。ECE 高意味着预测概率不能直接当作可靠性估计，在实际应用中会低估正确预测的置信度。

**改进**：在验证集上拟合单个温度参数 `T`（最小化验证 NLL），对测试 logits 做 `logits / T` 后 softmax；不影响预测类别与准确率。

- 拟合结果 `T=0.5492`（T<1， sharpen 概率）。
- 测试集 ECE：**0.1678 → 0.0097**；NLL：**0.3465 → 0.1923**；准确率保持 **94.10%** 不变。
- 校准曲线（第 7 节 `final_calibration.png`）显示温度缩放后各置信度区间的经验准确率贴近对角线；圆点大小表示区间样本占比，绝大多数样本集中在高置信度区间，缩放后该区间与对角线高度重合。

### 8.3 鲁棒性分析：图像损坏下的性能下降

对第 6.6 节三个 SimpleCNN 模型（无增强 / Cutout / Mixup，均 30 epochs，测试集直接评估、无 TTA）施加常见图像损坏：

| 损坏类型 | no_aug | cutout | mixup |
| --- | ---: | ---: | ---: |
| clean（干净测试集） | 82.49% | 85.67% | **87.01%** |
| Gaussian noise σ=0.10 | **31.28%** | 30.99% | 31.26% |
| Gaussian noise σ=0.20 | 14.99% | **17.03%** | 17.00% |
| Gaussian blur (3×3, σ=1) | **50.50%** | 47.50% | 48.85% |
| Brightness ×0.6 | 79.10% | 81.38% | **84.28%** |
| Contrast ×0.5 | 75.23% | 76.01% | **81.29%** |
| Translation (+4,+4) px | 65.00% | 82.28% | **82.70%** |
| Occlusion 12×12 center | 44.32% | **69.89%** | 57.26% |
| **损坏平均（不含 clean）** | 51.49% | **57.87%** | 57.52% |

![鲁棒性对比](results/figures/robustness.png)

**分析：**

- **平移**：无增强模型从 82.49% 跌至 65.00%（-17.49 pp）；Cutout / Mixup 模型仍有 82.28% / 82.70%，基本不掉点，因为随机裁剪增强显式训练了平移不变性（随机裁剪使目标位置变化）。
- **中心遮挡**：无增强模型跌至 44.32%；Cutout 模型 69.89%（+25.57 pp），因为训练时随机遮挡迫使网络利用剩余区域与上下文；Mixup 57.26%（+12.94 pp）也有改善但不如 Cutout 专门针对遮挡。
- **亮度/对比度**：Mixup 最好（84.28% / 81.29%），比无增强高 5.18 / 6.06 pp；混合图像让模型不依赖单一像素强度。
- **Gaussian 噪声 / 模糊**：所有模型都严重下降（噪声 σ=0.1 约 31%，σ=0.2 约 17%，模糊约 48–50%），增强模型并未解决。原因：训练中从未见过像素级噪声/模糊，且输入标准化后小幅噪声被放大；这是当前 CNN 的明显短板。
- **总平均**：Cutout / Mixup 将损坏平均准确率从 51.49% 提升到 57.87% / 57.52%（+6.38 / +6.03 pp），但绝对水平仍低，说明对分布外损坏的鲁棒性需要专门的增强或训练策略。

### 8.4 改进方案与实验证据汇总

| CNN 问题 | 改进方案 | 实验证据 |
| --- | --- | --- |
| 浅层网络表达力不足 | 加深卷积、ResNet 残差 + BatchNorm | 6.1：SimpleCNN 3 层 75.98% → 6 层 86.42% → ResNet-18(w32) 90.08% → ResNet-18 91.32% |
| 过拟合（无增强时训练 98.36%） | 数据增强、Dropout、Label Smoothing、Mixup、Weight Decay | 6.3：Dropout 0.2 将无增强验证准确率 81.88%→84.50%；6.6：basic 增强 84.46%→87.26%，Mixup 87.30% |
| 归一化不稳定/收敛慢 | BatchNorm（对照 GroupNorm/LayerNorm/无归一化） | 6.2：BatchNorm 81.54% 最高，无归一化 79.82%，Group/Layer 78.20%/77.88% |
| 超参数依赖人工经验 | 5 折交叉验证 + 控制搜索 | 6.5：CV 平均 75.17% → 87.21%；HPO 最优 SGD lr=0.1, wd=5e-4, Dropout 0 |
| 单模型方差大、性能有限 | 多种子模型集成 + 水平翻转 TTA | 7.3：最佳单模型测试 93.67% → 3 模型集成 + TTA 94.10%；TTA 单独提升验证 93.90%→94.22% |
| 概率不可靠（欠自信，ECE 0.168） | 验证集拟合温度缩放 | 7.3/8.2：测试 ECE 0.1678→0.0097，NLL 0.3465→0.1923，准确率不变 |
| 对平移/遮挡/亮度变化敏感 | 随机裁剪、Cutout、Mixup | 8.3：平移 65.00%→82.7%，遮挡 44.32%→69.89%，亮度 79.10%→84.28% |
| 对像素噪声/模糊仍不鲁棒 | 尚未解决；可加入高斯噪声/模糊增强、RandAugment/AutoAugment、CIFAR-10-C 训练或去噪前端 | 8.3：噪声 σ=0.2 仅约 17%，模糊约 48–50% |
| 类间细粒度混淆（cat↔dog 等） | 更强骨干（ResNet-34/wide）、注意力/SE、更长训练、知识蒸馏、更多数据 | 当前未做；混淆矩阵显示 cat 86.5%、dog 90.7%，是最主要错误来源 |

### 8.5 进一步改进方向

1. **更强训练策略**：AutoAugment / RandAugment / Random Erasing、SiLU/GELU、Mixup/CutMix 组合、更长余弦训练（100–200 epochs），在 ResNet-18 上有望继续提升 1–2 个百分点。
2. **结构改进**：ResNet-34 / WideResNet、SE 注意力、更宽通道或 [Conv 3×3 + 3×3] 堆叠（本实验 k=5 优于 k=3 的结论也支持更大有效感受野）；可加入特征金字塔/多尺度特征。
3. **鲁棒性**：训练时加入 Gaussian noise、blur、JPEG 压缩等损坏增强，或在 CIFAR-10-C 上做鲁棒训练；测试时使用多尺度/多裁剪 TTA。
4. **校准与可靠性**：温度缩放只改整体尺度；可结合 Mixup 温度校准、深度集成/MC Dropout 估计不确定性，用于拒识（低置信度样本交由人工）。
5. **计算效率**：模型剪枝/量化/知识蒸馏，在保持 94%+ 精度的同时降低推理成本。

## 9. 结论与局限性

### 9.1 主要结论

- **必做任务完整实现**：从零搭建可配置的 VGG 风格 `SimpleCNN` 与残差网络 `ResNetCIFAR`，实现 BatchNorm/GroupNorm/LayerNorm/InstanceNorm/无归一化、Dropout2d/Dropout、Adam/AdamW/SGD、余弦退火 + warmup、Label Smoothing、Mixup、验证集选模型与早停；18 项单元测试全部通过。
- **Dropout 与 Normalization**：BatchNorm 优于无归一化与 Group/LayerNorm（81.54% vs 79.82%/78.20%/77.88%）；无增强时 Dropout 0.2 将验证准确率从 81.88% 提升到 84.50% 并把末轮泛化差距从 21.80 pp 降到 2.35 pp，Dropout 0.4 则过强欠拟合（77.34%）。
- **网络深度与卷积核**：加深 SimpleCNN（3→6 卷积层）验证准确率从 75.98% 提升到 86.42%；ResNet-18(w32) / ResNet-18 分别达到 90.08% / 91.32%。卷积核消融中 5×5 最好（85.82%），1×1 仅 40.32%，7×7 因参数多/优化难回落到 84.06%；特征可视化显示 k=1 只做颜色混合，k=3/5/7 能提取边缘与轮廓。
- **交叉验证与超参数优化**：8 组控制搜索的最优配置为 SGD lr=0.1、Dropout=0、wd=5e-4、3×3 卷积核（单次验证 87.98%）；5 折交叉验证中基线平均 75.17%±0.55%，HPO 最优 87.21%±0.48%，提升 12.04 个百分点，验证了调参的稳定性。
- **数据增强与正则化**：无增强 84.46% → basic 87.26% → Mixup 87.30%；Cutout 在 30 epoch 下准确率略低（86.58%）但显著提升平移/遮挡鲁棒性。
- **最终模型与集成**：ResNet-18(width 32) + basic 裁剪翻转 + Mixup(α=0.2) + Label Smoothing 0.1 + SGD 余弦 warmup，训练 3 个种子并做概率平均集成 + 水平翻转 TTA，在从未参与调参的 10,000 张测试图像上取得 **94.10%** 准确率；验证集 94.22%，两者仅差 0.12 pp。
- **问题分析与改进**：混淆矩阵与错误样本揭示 cat↔dog、truck↔automobile、bird↔airplane/ship 等细粒度混淆与小目标/背景偏置问题；Mixup+LS 导致欠自信（ECE 0.168），温度缩放（T=0.549）将测试 ECE 降至 0.0097、NLL 0.3465→0.1923；Cutout/Mixup 分别显著改善遮挡/平移/亮度鲁棒性，但噪声与模糊仍然薄弱。

### 9.2 局限性

1. **随机种子**：除最终集成使用 3 个种子外，各消融与 HPO 实验均为单种子（seed=0），1 个百分点以内的差异可能受随机波动影响；6.5 节的 5 折 CV 提供了基线/最优配置的标准差参考（约 0.5 pp）。
2. **训练预算**：HPO 与交叉验证使用 15 epochs 的 SimpleCNN，结论用于筛选方向；最终 ResNet 配置为 35 epochs（RTX 4080 SUPER 上约 99 s/种子），未进行 100+ epochs 的长训练，因此 94.10% 不是该架构的上限。
3. **模型规模**：最终使用 width-32 的轻量 ResNet-18（2.80M 参数）以在 GPU 预算内完成 3 种子集成；完整 ResNet-18（11.17M）在 20 epochs 已比 width-32 高 1.24 pp，更长训练/集成可能更高。ResNet-34 代码已实现但受共享 GPU 时间限制未纳入主表。
4. **时间测量**：实验在共享 GPU 环境中运行，训练时间受其他进程负载影响，仅用于相对量级参考，不是严格 benchmark。
5. **鲁棒性范围**：鲁棒性实验仅使用 6 种简单合成损坏（噪声、模糊、亮度、对比度、平移、遮挡），未覆盖 CIFAR-10-C 的全部 15 类/5 级损坏，也未做对抗攻击评估。
6. **测试集使用**：测试集仅在最终模型确定后用于最终评估与误差/鲁棒性分析，未参与模型选择；但最终评估包含单模型与集成，单模型测试结果仅作对照，未据此改动模型。
7. **概率校准**：温度缩放只拟合一个全局标量，不能修复排序错误；更细粒度的校准（类别条件温度、向量缩放）未展开。

## 10. 复现实验

```bash
# 1. 单元测试
pytest -q tests/test_core.py

# 2. 全部验证集消融实验（架构 / 归一化 / Dropout / 卷积核 / 增强）
python scripts/run_experiments.py --study all --force

# 3. HPO 与 5 折交叉验证
python scripts/run_cv_hpo.py --study all --force

# 4. 卷积核与特征图可视化
python scripts/visualize_kernels.py

# 5. 最终 3 种子模型（只用验证集选模型）
python scripts/train_final.py --seeds 0,1,2 --epochs 35 --force

# 6. 最终测试集评估、集成、TTA、校准与图表
python scripts/evaluate_final.py \
  --checkpoints checkpoints/final_seed0.pt \
                checkpoints/final_seed1.pt \
                checkpoints/final_seed2.pt \
  --tta --evaluate-test \
  --output results/final/final_eval.json

# 7. 鲁棒性评估与汇总
python scripts/evaluate_robustness.py \
  --checkpoints checkpoints/aug_none.pt checkpoints/aug_cutout.pt checkpoints/aug_mixup.pt \
  --names no_aug cutout mixup
python scripts/summarize_results.py
```

所有实验的随机种子、数据划分、超参数记录在 `results/` 的 JSON 与 CSV 中；官方测试集仅在最终评估阶段使用。
