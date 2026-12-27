# A1：纯 NumPy 全连接神经网络 CIFAR-10 图像分类

本项目严格围绕作业要求实现：使用 **NumPy 从零编写** 全连接神经网络的前向传播、反向传播、损失、优化器与评估代码，不使用 PyTorch/TensorFlow（仅用 Matplotlib 画图）。

实验报告 LaTeX 源码见 `report.tex`，编译后的 PDF 见 `report.pdf`。

**要求与附加题对应关系：**

| 要求 | 实现/实验 | 报告位置 |
| --- | --- | --- |
| 前馈、反馈、评估用 NumPy 手写 | `src/layers.py`、`src/losses.py`、`src/model.py`、`src/optim.py`、`src/trainer.py` | 第 4、5 节 |
| 训练集/验证集/测试集划分，验证集调参 | 45,000/5,000/10,000 分层划分；验证集选模型，测试集仅最终评估一次 | 第 3、7 节 |
| 附加题 1：不同损失函数和正则化方法 | 交叉熵 vs MSE(softmax)；L1、L2、Dropout | 6.2、6.4 |
| 附加题 2：不同优化算法 | SGD、Momentum、Adam；Full-batch GD / Mini-batch GD / Online GD | 6.3 |
| 附加题 3：更多优化策略 | 输入归一化、Early stopping、L1/L2、Dropout、数据增强、余弦退火 | 6.4–6.7 |

## 1. 项目结构

```text
.
├── README.md
├── report.tex / report.pdf        # 实验报告 LaTeX 源码与编译结果
├── requirements.txt
├── train.py                      # 单次训练/评估入口
├── src/
│   ├── data.py                   # 数据加载、划分、标准化、数据增强
│   ├── layers.py                 # Linear、ReLU、Dropout
│   ├── losses.py                 # 交叉熵、MSE(softmax)
│   ├── model.py                  # MLP 前向/反向/评估/参数读写
│   ├── optim.py                  # SGD、Momentum、Adam
│   ├── trainer.py                # 训练循环、验证集选模型、测试评估
│   └── utils.py                  # JSON/检查点读写
├── scripts/
│   ├── run_experiments.py        # 批量运行验证集实验
│   ├── summarize_results.py      # 生成表格与图片
│   └── evaluate_final.py         # 从检查点复核测试集
├── tests/test_core.py            # 梯度检验与单元测试
├── results/                      # 实验 JSON、CSV 表格、图片
├── checkpoints/                  # 最终模型（gitignore）
└── data/                         # CIFAR-10（自动下载，gitignore）
```

## 2. 环境与运行

环境：Python 3.13、NumPy 2.5.5、Matplotlib 3.11.2（CPU）。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 梯度检验与单元测试（10 passed）
pytest -q

# 运行全部验证集实验（不读取测试集）
python scripts/run_experiments.py --study all --jobs 4 --threads 4

# 生成表格与图片
python scripts/summarize_results.py

# 训练最终模型（仅最终步骤使用 --evaluate-test）
python train.py \
  --hidden 512 --dropout 0.0 \
  --optimizer adam --lr 1e-3 --weight-decay 1e-4 \
  --epochs 60 --batch-size 128 --seed 0 \
  --lr-schedule cosine --augment --max-shift 4 \
  --evaluate-test \
  --save-checkpoint checkpoints/final_model.npz \
  --save-result results/final/final.json
```

常用可选参数：`--loss cross_entropy|mse`、`--l1-weight-decay`、`--normalization standard|unit|none`、`--early-stop-patience N`、`--lr-schedule constant|cosine`。

## 3. 数据划分与预处理

CIFAR-10 共 50,000 张训练图像、10,000 张测试图像，每张 3×32×32。

- **划分**：保留官方测试集完全不参与训练/调参；对 50,000 张训练图像按类别分层抽样，得到 45,000 张训练集和 5,000 张验证集（每类 500 张），划分种子 42。
- **展平**：每张图像展平为 3,072 维向量，作为全连接网络输入。
- **标准化**：按通道计算训练集均值/标准差（只在训练集上统计），做 `(x-mean)/std`。`--normalization` 另支持 `[0,1]` 缩放和原始 `[0,255]` 像素用于消融。
- **数据增强**：训练时随机水平翻转（p=0.5）和随机平移（4 像素零填充后裁剪 32×32）。

## 4. 模型与 NumPy 实现

### 4.1 网络与反向传播

```text
输入 3072 → [Linear → ReLU → (Dropout)] × L → Linear → 10 类 logits
```

- 线性层：`Z = A W + b`，He 正态初始化 `W ~ N(0, sqrt(2/fan_in))`，偏置为 0。
- 反向传播：`dW = Aᵀ dZ`，`db = Σ dZ`，`dA = dZ Wᵀ`；ReLU 梯度为 `dZ ⊙ 1[Z > 0]`；Dropout 训练时按 `1/(1-p)` 反向缩放，评估时关闭。
- 损失函数（`--loss`）：
  - 交叉熵：`L = -(1/N) Σ log softmax(S)[i, y_i]`，`dS = (P - Y)/N`。
  - MSE(softmax)：`L = (1/2N) Σ ||softmax(S_i) - onehot(y_i)||²`，经 softmax Jacobian 反传。
- 正则化（只作用于权重矩阵，不作用于偏置）：
  - L2：`J = L + (λ₂/2) Σ ||W||²`，梯度 `+ λ₂ W`（`--weight-decay`）。
  - L1：`J = L + λ₁ Σ |W|`，梯度 `+ λ₁ sign(W)`（`--l1-weight-decay`）。
  - Dropout：隐藏层后随机置零（`--dropout`）。

### 4.2 优化器与训练策略

| 优化器 | 更新公式 |
| --- | --- |
| SGD | `θ ← θ - η g` |
| Momentum | `v ← μ v + g`，`θ ← θ - η v`，`μ=0.9` |
| Adam | `m ← β₁m+(1-β₁)g`，`v ← β₂v+(1-β₂)g²`，偏差修正后 `θ ← θ - η m̂/(√v̂+ε)`，`β₁=0.9, β₂=0.999` |

- **训练过程**：每 epoch 打乱训练集，按 `--batch-size` 分块（默认 128）计算梯度并更新；每 epoch 在验证集评估，保存验证准确率最高的参数（并列取验证损失更低者）。
- **Batch size**：支持 full-batch GD（45,000）、mini-batch GD（128 等）和 online GD（1）。
- **Early stopping**（`--early-stop-patience N`）：验证准确率连续 `N` 个 epoch 未提升则停止。
- **学习率调度**：常数或余弦退火（cosine）。
- **测试集使用**：所有调参实验只读取验证集；测试集仅在最终模型确定后评估一次。

## 5. 梯度检验

`tests/test_core.py` 用中心差分检查解析梯度（相对误差阈值 `1e-6`）：交叉熵与 MSE 损失梯度；无隐藏层、1 层、2 层 MLP（含 L1+L2 正则）；Dropout 训练/评估行为；SGD/Momentum/Adam 在二次函数上的下降；数据增强与参考循环一致；参数存取一致。共 **10 项测试全部通过**。

```bash
pytest -q tests/test_core.py
# 10 passed
```

## 6. 验证集实验

除特别说明外：MLP 默认 1 个 512 隐藏层、ReLU、Adam `lr=1e-3`、`weight_decay=1e-4`、batch 128、常数学习率、训练 20 epochs、`seed=0`。原始结果在 `results/studies/`，汇总表格在 `results/tables/`。

### 6.1 线性分类器 vs MLP

| 模型 | 参数量 | 最佳 epoch | 验证准确率 | 验证损失 |
| --- | ---: | ---: | ---: | ---: |
| 线性 Softmax | 30,730 | 7 | 37.72% | 1.8795 |
| MLP 512 | 1,578,506 | 13 | **52.02%** | 1.6363 |

![线性模型 vs MLP](results/figures/classifier_comparison.png)

非线性隐藏层带来约 14.3 个百分点的提升。线性模型只能学习原始像素的线性分类边界，而 MLP 能组合非线性特征；但全连接网络丢失了图像局部空间结构，参数多、上限低于 CNN。

### 6.2 不同损失函数（附加题 1）

固定 MLP 256，20 epochs：

| 损失函数 | 最佳 epoch | 验证准确率 | 验证损失（各自尺度） |
| --- | ---: | ---: | ---: |
| 交叉熵 | 13 | **51.84%** | 1.5902 |
| MSE（softmax 概率） | 20 | 50.84% | 0.3376 |

![损失函数对比](results/figures/loss_comparison.png)

交叉熵准确率更高、前期收敛更快，因为其梯度 `(P-Y)/N` 对错误类别直接惩罚，且在 softmax 置信度高但预测错误时仍保持较大梯度；MSE 在 softmax 饱和时梯度变小，前期收敛较慢（第 1 epoch 约 36%），到第 20 epoch 达到 50.84% 且仍在上升。不同损失的损失值尺度不同，不能直接比较大小。

### 6.3 不同优化算法与 batch size（附加题 2）

**优化器对比**（MLP 256，20 epochs；学习率经验证集简单调参：SGD/Momentum 0.02，Adam 3e-4）：

| 优化器 | 学习率 | 最佳 epoch | 验证准确率 | 验证损失 |
| --- | ---: | ---: | ---: | ---: |
| SGD | 0.02 | 19 | 51.78% | 1.4825 |
| Momentum | 0.02 | 15 | 49.94% | 1.8213 |
| Adam | 3e-4 | 10 | **51.90%** | 1.4580 |

![优化器对比](results/figures/optimizer_comparison.png)

Adam 前 10 个 epoch 收敛最快；SGD 调好学习率后最终准确率接近 Adam；Momentum 曲线波动较大，在当前学习率下未超过 SGD。不同优化器对学习率尺度较敏感，因此学习率本身对训练过程的影响不亚于优化器种类。

**Batch size 对比**（MLP 256，Adam，常数学习率；full/mini 使用 `lr=1e-3`，online 使用 `lr=1e-4`）：

| 方法 | Batch size | Epochs | 更新次数 | 最佳 epoch | 验证准确率 | 验证损失 | 时间 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full-batch GD | 45,000 | 40 | 40 | 40 | 44.38% | 1.5936 | 31.7 s |
| Mini-batch GD | 128 | 20 | ≈7,040 | 13 | **51.84%** | 1.5902 | 49.4 s |
| Online GD | 1 | 1 | 45,000 | 1 | 43.44% | 1.7383 | 89.4 s |

![Batch size 对比](results/figures/batch_size_comparison.png)

- **Full-batch GD**：每 epoch 只更新 1 次，40 epochs 仅 40 次更新，验证准确率稳定但只有 44.38% 且仍在上升；梯度准确但每 epoch 更新效率低。
- **Mini-batch GD**：20 epochs 达到 51.84%，同时利用 BLAS 矩阵计算效率，在更新次数、梯度噪声和速度之间最平衡。
- **Online GD**：1 个 epoch 更新 45,000 次，43.44%；单样本梯度噪声大、对学习率敏感，且 Python 逐样本循环无法利用大矩阵乘法，约 89.4 s/epoch，在纯 NumPy 中效率最低。

### 6.4 正则化方法（附加题 1/3）

固定 MLP 512，20 epochs：

| 配置 | 最佳 epoch | 验证准确率 | 验证损失 |
| --- | ---: | ---: | ---: |
| 基线（无 Dropout，L2=1e-4） | 13 | **52.02%** | 1.6363 |
| Dropout 0.3 | 18 | 51.34% | 1.4614 |
| L2（weight decay=1e-3） | 19 | 51.12% | 1.4659 |
| L1=1e-4 | 10 | 50.38% | 1.4231 |

![正则化对比](results/figures/regularization.png)

三种正则化都把验证损失从 1.64 降到约 1.42–1.47，说明它们抑制了过拟合、改善了输出校准；但在固定 20 epochs 的预算下，验证准确率反而略低 0.7–1.6 个百分点，属于“正则化抑制拟合导致短训练欠拟合”。L1 梯度为常数 `λ sign(W)`、使权重稀疏，L2 使权重整体收缩，Dropout 随机丢弃隐藏单元。过强的 L2/L1 会进一步欠拟合。在后续更长训练 + 数据增强 + 余弦退火配置中，不使用 Dropout 的验证准确率最高，因此最终模型未使用 Dropout。

### 6.5 输入归一化（附加题 3）

固定 MLP 256，20 epochs：

| 归一化方式 | 最佳 epoch | 验证准确率 | 验证损失 |
| --- | ---: | ---: | ---: |
| 按通道标准化（z-score） | 13 | **51.84%** | 1.5902 |
| 除以 255（`[0,1]`） | 19 | 46.50% | 1.5366 |
| 不归一化（`[0,255]`） | 1 | 17.30% | 7.9878 |

![归一化对比](results/figures/normalization_comparison.png)

标准化比只缩放到 `[0,1]` 高 5.34 个百分点；原始 `[0,255]` 输入使预激活/logits 过大、softmax 饱和，训练在第一个 epoch 后迅速塌缩到约 10% 随机猜测（验证损失约 `log(10)≈2.3026`）。归一化是保证梯度数值健康与稳定收敛的关键。

### 6.6 Early stopping（附加题 3）

固定 MLP 256，最多 40 epochs：

| 配置 | 实际 epochs | 是否早停 | 最佳 epoch | 验证准确率 | 验证损失 | 时间 |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| 固定训练 40 epochs | 40 | 否 | 33 | 52.12% | 2.1262 | 72.3 s |
| Early stop（patience=5） | 18 | 是 | 13 | 51.84% | 1.5902 | 41.4 s |

![Early stopping 对比](results/figures/early_stopping.png)

Early stopping 在第 18 epoch 停止，节省约 42.7% 训练时间，准确率仅低 0.28 个百分点，且最优检查点验证损失从 2.1262 降到 1.5902（避免后面章节的过拟合）。但验证准确率有波动，固定训练后来在第 33 epoch 达到 52.12%，说明 patience 太小可能错过后期提升。

### 6.7 数据增强与余弦退火（附加题 3）

固定 MLP 512，20 epochs：

| 配置 | 数据增强 | 学习率调度 | 最佳 epoch | 验证准确率 | 验证损失 |
| --- | :---: | --- | ---: | ---: | ---: |
| 基线 | 否 | 常数 | 13 | 52.02% | 1.6363 |
| 余弦退火 | 否 | 余弦 | 19 | 54.64% | 1.4920 |
| 增强 + 余弦退火 | 是 | 余弦 | 19 | **56.82%** | **1.2585** |

![数据增强与余弦退火](results/figures/augmentation.png)

余弦退火单独使用提升 2.62 个百分点；数据增强与余弦退火配合提升 4.80 个百分点，验证损失也最低。数据增强相当于正则化、减慢训练集拟合，短训练单独使用可能降低验证准确率，但配合充足训练和余弦退火能显著提升泛化。

## 7. 最终模型与测试结果

最终配置（由上述验证集实验选出）：`3072 → 512 (ReLU) → 10`，Adam `lr=1e-3`，weight decay `1e-4`，无 Dropout，水平翻转 + 4 像素平移，余弦退火 60 epochs，batch 128，seed 0。参数量 1,578,506。

| 指标 | 数值 |
| --- | ---: |
| 最佳 epoch（按验证准确率） | 57 |
| 验证准确率 / 验证损失 | 59.62% / 1.1668 |
| **测试准确率 / 测试损失** | **59.85% / 1.1595** |
| 训练耗时（CPU） | 158.0 s |

![最终训练曲线](results/figures/final_training_curves.png)

测试准确率 59.85% 与验证准确率 59.62% 接近，说明验证集模型选择有效、测试集没有参与调参。由于训练使用数据增强，训练损失/准确率是在增强后的 mini-batch 上统计的，因此后期训练准确率略低于干净验证集是正常现象。

| 类别 | 准确率 | 类别 | 准确率 |
| --- | ---: | --- | ---: |
| airplane | 65.20% | dog | 47.80% |
| automobile | 65.70% | frog | 72.80% |
| bird | 44.80% | horse | 66.40% |
| cat | 42.20% | ship | 76.20% |
| deer | 52.10% | truck | 65.30% |

![测试集混淆矩阵](results/figures/final_confusion_matrix.png)

交通工具有相对更高的准确率（ship 76.20%、truck 65.30%、automobile 65.70%、airplane 65.20%），动物类较弱（cat 42.20%、bird 44.80%、dog 47.80%）。混淆集中在相似类别之间，如 cat↔dog、airplane↔ship、automobile↔truck，反映全连接网络主要依赖颜色/整体纹理，缺乏局部形状与平移不变性。

## 8. 结论与局限性

- 纯 NumPy 完成前馈、反馈、损失、正则化、优化器和评估，10 项梯度/单元测试全部通过。
- 线性 Softmax 验证准确率 37.72%，MLP 512 达到 52.02%；交叉熵（51.84%）优于 MSE（50.84%）；SGD/Adam 约 51.8%–51.9%，mini-batch 128 优于同预算 full-batch（44.38%）和 online GD（43.44%）。
- L1、L2、Dropout 均降低验证损失但短训练下略降准确率；输入标准化（51.84%）远优于 `[0,1]` 缩放（46.50%）和原始像素（17.30%）；Early stopping 节省约 43% 时间；数据增强 + 余弦退火将验证准确率提高到 56.82%。
- 最终模型在 10,000 张从未参与训练/调参的测试图像上单次评估，测试准确率 **59.85%**。
- **局限**：受 CPU 训练预算限制，实验为单随机种子、20–60 epochs，1 个百分点内差异可能含随机波动；未实现 BatchNorm、CNN 等；full-batch/online 未训练至收敛；测试集只评估一次，未做多种子置信区间。

## 9. 复现实验

```bash
# 1. 测试
pytest -q tests/test_core.py          # 10 passed

# 2. 全部验证集实验（约 8 个 study）
python scripts/run_experiments.py --study all --jobs 4 --threads 4

# 3. 表格与图片
python scripts/summarize_results.py

# 4. 最终模型（配置见第 7 节）
python train.py \
  --hidden 512 --dropout 0.0 --optimizer adam --lr 1e-3 \
  --weight-decay 1e-4 --epochs 60 --batch-size 128 --seed 0 \
  --lr-schedule cosine --augment --max-shift 4 --evaluate-test \
  --save-checkpoint checkpoints/final_model.npz \
  --save-result results/final/final.json

# 5. 从检查点复核测试集
python scripts/evaluate_final.py \
  --checkpoint checkpoints/final_model.npz \
  --output results/final/final_eval.json
```

所有实验的随机种子、数据划分和超参数都记录在代码与 `results/` JSON 中；CPU NumPy 运算可复现。
