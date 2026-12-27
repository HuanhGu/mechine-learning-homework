# A3：基于 VAE 的 CIFAR-10 图像生成实验报告

本实验完成三项内容：

| 题目 | 要求 | 完成情况 | 报告位置 |
| --- | --- | --- | --- |
| 主任务（30 分） | 用生成模型 VAE 在 CIFAR-10 上训练生成器并生成新图像 | 卷积 VAE（β=1，latent=128）完整实现、训练、采样、重构、插值、潜变量遍历、β/潜变量维度消融与定量评价（FID/IS/SSIM/活跃单元等） | 第 2–4 节 |
| 附加题 1（10 分） | 复现条件生成网络（conditional VAE 或 GAN）并与第一题比较生成图像差异 | 实现并训练 **CVAE**（分析并修复后验塌缩与标签旁路问题），并额外实现 **Conditional DCGAN** 作为对比；与无条件 VAE 从图像质量、类别可控性、多样性、训练稳定性多维度比较 | 第 5 节 |
| 附加题 2（10 分） | 定义一个图像生成问题，调研现有方法，设计方案并分析可行性与创新性（无需代码） | 提出 **ViTac-Gen：图像驱动、触觉可读性约束、个性化的触觉图形生成**，包含问题定义、方法调研、系统设计与可行性/创新性分析 | 第 6 节 |

---

## 1. 项目结构、环境与复现

### 1.1 目录结构

```text
A3_VAE/
├── README.md                     # 本实验报告
├── requirements.txt
├── train.py                      # VAE / CVAE 单次训练入口
├── train_cgan.py                 # Conditional GAN 训练入口
├── src/
│   ├── data.py                   # CIFAR-10 加载与分层 45k/5k/10k 划分
│   ├── models.py                 # ConvEncoder / ConvDecoder / VAE / CVAE
│   ├── losses.py                 # Bernoulli NLL、解析 KL、β-VAE、free bits
│   ├── trainer.py                # 训练循环、KL warm-up、梯度反转正则
│   ├── metrics.py                # PSNR、SSIM、FID、IS、特征多样性
│   ├── classifier.py             # 辅助 CIFAR-10 分类器（语义评估用）
│   ├── cgan.py                   # Conditional DCGAN
│   ├── eval_utils.py             # 检查点加载、采样、编码
│   ├── plotting.py               # 图像网格绘图
│   └── utils.py                  # 随机种子、JSON、检查点
├── scripts/
│   ├── run_experiments.py        # 批量训练主实验 / β 消融 / latent 消融
│   ├── train_classifier.py       # 训练辅助分类器（干净版 89.42%，模糊鲁棒版 86.79%）
│   ├── evaluate_generation.py    # VAE/CVAE 定量评估 → results/eval/*.json
│   ├── evaluate_cgan.py          # cGAN 定量评估
│   ├── evaluate_class_fid.py     # 类条件 FID 矩阵（类别可控性验证）
│   ├── evaluate_all.py           # 一键评估全部检查点
│   ├── make_figures.py           # 生成全部图与 CSV 表
│   └── make_bonus2_diagram.py    # 附加题 2 框架图
├── tests/test_core.py            # 13 项单元测试（梯度、KL、free bits、模型、指标、划分）
├── results/
│   ├── runs/*.json               # 训练曲线与配置
│   ├── eval/*.json               # 测试集评估结果
│   ├── figures/*.png             # 报告插图
│   └── tables/*.csv              # 汇总表格
├── checkpoints/                  # 模型权重（gitignore）
└── data/                         # CIFAR-10（gitignore）
```

### 1.2 环境

- Python 3.13，PyTorch 2.6.0 + CUDA 12.4，torchvision 0.21.0，NumPy 2.5.5，Matplotlib 3.11.2
- GPU：NVIDIA GeForce RTX 4080 SUPER（32 GB 显存）
- 所有实验固定随机种子（数据划分 seed=42，训练 seed=42）

### 1.3 复现命令

```bash
# 单元测试（13 passed）
python -m pytest -q tests/test_core.py

# 训练辅助分类器（语义评估器；干净版 + 模糊鲁棒版）
python scripts/train_classifier.py
python scripts/train_classifier.py --blur-prob 0.5 --blur-max 2.0 \
  --save-checkpoint checkpoints/cifar_classifier_blur.pt \
  --save-result results/classifier_blur.json

# 主实验：无条件 VAE + 条件 CVAE（各 50 epochs）
python scripts/run_experiments.py --study main

# β 消融（β ∈ {0.1, 1, 4, 16}，25 epochs）
python scripts/run_experiments.py --study beta

# 潜变量维度消融（d ∈ {2, 8, 32, 128, 256}，25 epochs）
python scripts/run_experiments.py --study latent

# 附加对比：Conditional GAN（40 epochs）
python train_cgan.py --epochs 40

# 全部评估 + 生成图表与表格
python scripts/evaluate_all.py
python scripts/evaluate_class_fid.py --name vae_b1_z128 --checkpoint checkpoints/vae_b1_z128.pt
python scripts/evaluate_class_fid.py --name cvae_z128 --checkpoint checkpoints/cvae_z128.pt
python scripts/evaluate_class_fid.py --name cgan_z128 --checkpoint checkpoints/cgan_z128.pt
python scripts/make_figures.py
```

---

## 2. 模型原理

### 2.1 变分自编码器（VAE）

VAE 用隐变量 $z$ 建模数据分布 $p_\theta(x)=\int p(z)p_\theta(x|z)\,dz$，其中先验 $p(z)=\mathcal{N}(0,I)$。直接最大化边际似然不可行，因此引入变分分布 $q_\phi(z|x)$，由 Jensen 不等式得到证据下界（ELBO）：

$$
\log p_\theta(x)
=\log \mathbb{E}_{q_\phi(z|x)}\!\left[\frac{p_\theta(x,z)}{q_\phi(z|x)}\right]
\ge \mathbb{E}_{q_\phi(z|x)}[\log p_\theta(x|z)]
-\mathrm{KL}\!\left(q_\phi(z|x)\,\|\,p(z)\right).
$$

训练目标是最小化负 ELBO：

$$
\mathcal{L}_{\text{VAE}}(\theta,\phi;x)
= \underbrace{\mathbb{E}_{q_\phi(z|x)}[-\log p_\theta(x|z)]}_{\text{重建项}}
+ \underbrace{\mathrm{KL}(q_\phi(z|x)\|p(z))}_{\text{正则项}}.
$$

具体设置：

- 编码器输出对角高斯 $q_\phi(z|x)=\mathcal{N}(\mu,\mathrm{diag}(\sigma^2))$，网络预测 $\mu$ 与 $\log\sigma^2$；
- 重参数化技巧：$z=\mu+\sigma\odot\epsilon,\ \epsilon\sim\mathcal{N}(0,I)$，使梯度可穿过随机采样；
- 先验为标准正态，KL 有解析式（对潜变量维度求和）：
  $$\mathrm{KL}=-\frac12\sum_{j=1}^{d}\left(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2\right);$$
- 解码器在像素空间输出 Bernoulli 分布 logits，数据缩放到 $[0,1]$，重建项为像素级二元交叉熵（对 $3\times32\times32$ 像素求和）：
  $$-\log p_\theta(x|z)=\sum_{c,h,w}\left[-x_{chw}\log \hat{x}_{chw}-(1-x_{chw})\log(1-\hat{x}_{chw})\right],\quad \hat{x}=\sigma(f_\theta(z)).$$
- KL 项同时可理解为“速率” $R=\mathbb{E}_x[\mathrm{KL}(q(z|x)\|p(z))]$，重建项为“失真” $D$，VAE 在率失真之间取舍。本报告使用潜变量维度 128；测试集平均 KL 约 33 nats/图像。

### 2.2 β-VAE

为了控制潜变量信息瓶颈，引入可调系数 $\beta$：

$$
\mathcal{L}_{\beta}=\mathbb{E}_{q_\phi(z|x)}[-\log p_\theta(x|z)]
+\beta\,\mathrm{KL}(q_\phi(z|x)\|p(z)).
$$

- $\beta<1$：弱化 KL 正则，潜变量携带更多信息、重建更清晰，但先验匹配更差、采样可能偏离先验；
- $\beta>1$：强化 KL，潜变量更稀疏/更接近先验，可能丢失信息甚至后验塌缩（大量潜变量维度 KL≈0，解码器忽略 $z$）；
- $\beta=1$ 即标准 ELBO。

后文通过 $\beta\in\{0.1,1,4,16\}$ 消融展示这一权衡。

### 2.3 卷积 VAE 网络结构

输入图像 $x\in\mathbb{R}^{3\times32\times32}$，潜变量维度 $d=128$。

**编码器**（4 个 stride=2 卷积，空间尺寸 $32\to16\to8\to4\to2$）：

| 层 | 配置 | 输出 |
| --- | --- | --- |
| Conv1 | $4\times4$, stride 2, 3→64, BN, ReLU | $64\times16\times16$ |
| Conv2 | $4\times4$, stride 2, 64→128, BN, ReLU | $128\times8\times8$ |
| Conv3 | $4\times4$, stride 2, 128→256, BN, ReLU | $256\times4\times4$ |
| Conv4 | $4\times4$, stride 2, 256→512, BN, ReLU | $512\times2\times2$ |
| FC | 2048→512, ReLU | 512 |
| Head | Linear 512→128 ×2 | $\mu,\log\sigma^2\in\mathbb{R}^{128}$ |

**解码器**（潜变量→图像，空间尺寸 $4\to8\to16\to32$）：

| 层 | 配置 | 输出 |
| --- | --- | --- |
| FC | $128\to 512\times4\times4$, reshape | $512\times4\times4$ |
| Deconv1 | $4\times4$, stride 2, 512→256, BN, ReLU | $256\times8\times8$ |
| Deconv2 | $4\times4$, stride 2, 256→128, BN, ReLU | $128\times16\times16$ |
| Deconv3 | $4\times4$, stride 2, 128→64, BN, ReLU | $64\times32\times32$ |
| Conv | $3\times3$, 64→3 | $3\times32\times32$ logits |

参数量：VAE 为 7,749,827；CVAE 为 8,029,203（含标签嵌入、条件投影和辅助分类头）。生成时取解码器 Bernoulli 概率 $\hat{x}=\sigma(\text{logits})$ 作为图像（避免逐像素二值采样噪声；这是 VAE 图像生成文献中的常见做法）。

### 2.4 条件 VAE（CVAE）

CVAE 最大化条件边际似然 $\log p_\theta(x|y)$ 的下界：

$$
\mathcal{L}_{\text{CVAE}}
=\mathbb{E}_{q_\phi(z|x,y)}[-\log p_\theta(x|z,y)]
+\mathrm{KL}\!\left(q_\phi(z|x,y)\|p(z)\right).
$$

在 VAE 基础上加入类别信息 $y\in\{0,\dots,9\}$ 的方式：

1. **编码器条件化**：类别嵌入 $e_y\in\mathbb{R}^{32}$ 经线性层投影为 16 通道，在空间上广播成 $16\times32\times32$ 的条件图，与图像拼接成 19 通道送入编码器第一层卷积；
2. **解码器条件化**：将 $e_y$ 与潜变量 $z$ 拼接为 $128+32=160$ 维后送入解码器全连接层；
3. **生成**：采样时给定类别 $y$，取 $z\sim\mathcal{N}(0,I)$，解码得到 $p_\theta(x|z,y)$。

CVAE 的工程难点在后文第 5 节通过三个训练版本具体分析：标准 ELBO 下会出现**后验塌缩**（标签提供的类别信息让解码器不再依赖 $z$，128 维中仅 6 维活跃）；加入 KL warm-up 与 free bits 可解决塌缩，但会出现**标签旁路**（$z$ 仍编码了类别，解码器忽略 $y$，条件生成不受控）；最终通过**梯度反转的类不变性正则**（辅助分类器从 $\mu$ 预测 $y$，经 Gradient Reversal Layer 反向，迫使 $z$ 丢弃类别信息，解码器只能依赖 $y$）实现真正的类别可控生成。该对比本身是本次实验的重要发现。

### 2.5 Conditional GAN（附加对比）

为了与 VAE 的模糊样本对比，额外实现条件 DCGAN：

- **生成器** $G(z,y)$：$z\sim\mathcal{N}(0,I)$（128 维）与类别 one-hot（10 维）拼接 → FC 到 $256\times4\times4$ → BN+ReLU → 3 层转置卷积（4→8→16→32，通道 256→128→64→32，BN+ReLU）→ $3\times3$ 卷积 → Tanh，输出 $[-1,1]$，采样时线性映射到 $[0,1]$；
- **判别器** $D(x,y)$：图像与 10 通道类别图在通道维拼接成 13 通道，4 层 $4\times4$ stride-2 卷积（64→128→256→256），每层使用 Spectral Normalization + LeakyReLU(0.2)，最后 FC 到标量；
- **损失**：带谱范数的 hinge loss
  $$
  \mathcal{L}_D=\mathbb{E}[\max(0,1-D(x,y))]+\mathbb{E}[\max(0,1+D(G(z,y),y))],\quad
  \mathcal{L}_G=-\mathbb{E}[D(G(z,y),y)];
  $$
- **训练细节**：Adam（lr $2\times10^{-4}$，$\beta=(0.5,0.999)$），batch 128，40 epochs，随机水平翻转，生成器权重做 EMA（decay 0.999）。

---

## 3. 实验设置与评价指标

### 3.1 数据划分与预处理

- CIFAR-10：50,000 张训练图像、10,000 张测试图像，$3\times32\times32$，10 类。
- **分层划分**：官方测试集完全保留作最终评价；50,000 训练图像按类别分层划分为 45,000 训练 + 5,000 验证（每类 500 张验证），划分种子 42。模型选择（最佳 epoch）仅依据验证集 ELBO，测试集只在最终评估使用一次。
- 像素先缩放到 $[0,1]$（ToTensor），不做逐通道标准化（Bernoulli 似然要求 $[0,1]$ 范围）。VAE/CVAE 主实验不使用数据增强；cGAN 使用随机水平翻转。

### 3.2 训练超参数

| 项目 | VAE（主任务） | CVAE（附加题 1） | cGAN（附加对比） |
| --- | --- | --- | --- |
| 潜变量维度 | 128 | 128 | 128 |
| β | 1.0 | 1.0（KL warm-up 10 epochs + free bits 0.25 + GRL 正则） | — |
| batch size | 128 | 128 | 128 |
| 优化器 | Adam, lr $10^{-3}$, weight decay 0 | Adam, lr $10^{-3}$ | Adam, lr $2\times10^{-4}$, $\beta_1=0.5$ |
| 学习率调度 | Cosine（$10^{-3}\to10^{-5}$） | Cosine（$10^{-3}\to10^{-5}$） | 常数 |
| epochs | 50 | 50 | 40 |
| 模型选择 | 验证集 ELBO 最低 | 验证集 ELBO 最低 | 最后一轮（EMA 生成器） |

### 3.3 定量评价指标

1. **测试 ELBO / 重建 NLL / KL**：在 10,000 张测试集图像上计算（$z$ 重参数化采样，β=1 的负 ELBO 分项）；ELBO 越低越好，KL 反映潜变量使用量。
2. **重构指标（后验均值）**：用 $\hat{x}=\sigma(f_\theta(\mu))$ 与真实 $x$ 计算
   - MSE：全图逐像素均方误差；
   - PSNR：$10\log_{10}(1/\mathrm{MSE}_{\text{image}})$ 按图像平均（像素范围 $[0,1]$，单位 dB）；
   - SSIM：11×11 高斯窗口（$\sigma=1.5$）的 RGB 结构相似度平均。
3. **FID（Fréchet Inception Distance）**：使用 ImageNet 预训练 Inception-v3（torchvision `Inception_V3_Weights.IMAGENET1K_V1`，`transform_input=False`），图像双线性缩放到 $299\times299$ 并按 ImageNet 均值/方差标准化；取 `avgpool` 的 2048 维特征；生成 10,000 张样本与 CIFAR-10 测试集 10,000 张真实图像比较：
   $$\mathrm{FID}=\|\mu_1-\mu_2\|^2+\mathrm{Tr}(C_1+C_2-2(C_1C_2)^{1/2}).$$
   越低越好。说明：此处重采样细节（双线性插值）与原始 FID 论文的 PIL resize 略有差异，因此绝对值主要用于本实验内部比较；真实测试集在同一实现下的 Inception Score 为 10.138，可作为参考。
4. **Inception Score（IS）**：用 Inception-v3 的 ImageNet 分类 logits，分 10 组计算 $\exp(\mathbb{E}_x[\mathrm{KL}(p(y|x)\|p(y))])$ 的均值±标准差；越高表示样本清晰且类别多样。
5. **活跃单元（Active Units）**：在 5,000 张验证集上计算每个潜变量维度的 $\mathrm{Var}_x(\mathbb{E}[z_i|x])$，阈值 0.01，统计活跃维度数 $A=\#\{i:\mathrm{Var}(\mu_i)>0.01\}$；同时记录每个维度的平均 KL。用于诊断后验塌缩与信息分配。
6. **辅助分类器语义评估**：训练一个从头开始的 SmallCNN（约 1.4M 参数，BN-ReLU，4 个卷积块，交叉熵，15 epochs，随机裁剪+水平翻转增强），在验证集最佳 89.76%，测试集准确率 **89.42%**。该分类器仅用于评价生成样本的语义，不参与任何生成模型训练：
   - 条件模型：类别均衡生成 10,000 张（每类 1000 张），计算分类器预测类别与指定条件的**一致率（conditional accuracy）**、逐类一致率；
   - 无条件模型：生成 10,000 张先验样本，统计分类器预测的**类别边缘分布**、边缘熵（最大 $\log 10=2.303$）、类别覆盖率（占比 >1% 的类别数）、平均置信度与平均预测熵；
   - **模糊偏差校正**：实验发现，在真实 CIFAR-10 测试图像上叠加高斯模糊后，干净训练的分类器准确率从 89.2% 跌至 $\sigma=1$ 时的 41.7%、$\sigma=2$ 时的 19.2%，且 $\sigma=2$ 时预测为 `cat` 的比例从 8.8% 升至 66.1%——与 VAE 样本上的偏差模式一致。这说明直接用干净分类器评价模糊生成样本会严重低估语义质量。因此额外训练一个**模糊鲁棒分类器**（训练时以概率 0.5 施加 $\sigma\in[0.3,2.0]$ 的高斯模糊增强，其余设置相同）：其干净测试准确率 86.79%，$\sigma=1$ 模糊测试准确率 83.29%，$\sigma=2$ 模糊测试准确率 74.76%。报告同时给出两个分类器的结果，并以模糊鲁棒分类器作为模糊 VAE/CVAE 样本的主要语义参考。
7. **特征多样性（Diversity）**：在 Inception 2048 维特征（L2 归一化）上随机采样 4000 对样本，计算平均余弦距离 $1-\cos(f_i,f_j)$；条件模型还计算类内多样性（每类内部 1000 对）。
8. **类条件 FID 矩阵（Class-FID）**：为避免分类器对模糊图像的偏置，进一步用 Inception 特征直接度量类别可控性：对每个请求类别 $c$ 生成 1000 张样本，与真实测试集中每个类别 $r$ 的 1000 张图像计算 FID，得到 $10\times10$ 矩阵 $M_{c,r}$。若类别条件有效，对角线（$r=c$）FID 应显著低于非对角线（$r\ne c$）。定义：对角平均 FID、非对角平均 FID、对齐度 $\Delta=\overline{M}_{\text{off}}-\overline{M}_{\text{diag}}$（越大越好）以及最近类别匹配率（$\arg\min_r M_{c,r}=c$ 的比例）。无条件模型不具备类别控制，其各行分布相同，\(\Delta\approx0\)。

---

## 4. 主任务：无条件 VAE 实验结果与分析

### 4.1 训练过程

![VAE 训练曲线](results/figures/fig_loss_curves.png)

主 VAE（β=1，latent=128，50 epochs，7.75M 参数）的训练/验证曲线见上图，最佳验证集 ELBO 出现在第 50 轮（1823.51 nats）：

- 总损失从第 1 轮约 1946 快速下降到第 10 轮约 1836，随后缓慢收敛到约 1820（训练）/1824（验证）；训练与验证差距约 5 nats，未出现明显过拟合；
- 重建 NLL（像素求和）从约 1926 降至 1786（训练）/1790（验证），验证 PSNR（采样 $z$）由 16.3 dB 提升至 18.9 dB；
- KL 从 20 nats 上升到约 33.5 nats 后趋稳，说明潜变量逐步被使用；训练末期学习率余弦退火到 $10^{-5}$。

### 4.2 定量结果

| 模型 | 参数 | 最佳 epoch | 测试 ELBO | 重建 NLL | KL | MSE | PSNR(dB) | SSIM | 活跃单元 | FID↓ | IS↑ | 多样性 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 无条件 VAE | 7.75M | 50 | 1825.66 | 1792.49 | 33.16 | 0.01303 | 19.42 | 0.612 | 69/128 | 160.59 | 2.575±0.048 | 0.268 |

解读：

- **重构**：后验均值重构达到 PSNR 19.42 dB、SSIM 0.612——能恢复主体颜色、粗略形状与空间布局，但高频边缘、纹理、文字等细节严重丢失；
- **先验采样质量**：FID 160.59、IS 2.58（真实数据 IS 10.14），表明无条件 VAE 从先验采样的图像分布仍明显偏离真实 CIFAR-10：样本整体模糊、语义边界不清；
- **潜变量使用**：69/128 个维度活跃（阈值 0.01），KL 集中在约前 25 个主维度（最高单维 2.85 nats，尾部大量维度 KL≈$10^{-4}$），说明 128 维对该数据集存在冗余，实际有效信息约 33 nats/图像；
- **类别分布与分类器偏差**：干净训练的分类器对无条件先验样本的预测严重偏向 `cat`（71.1%）与 `bird`（13.5%），覆盖 6/10 类，边缘熵仅 1.01，置信度 0.632；但正如 3.3 节所述，该分类器在真实图像加模糊后也会退化为 cat 偏好，因此这不是模型“只会生成猫”的证据。用模糊鲁棒分类器重评后，预测分布为 airplane 7.5%、automobile 3.5%、bird 18.6%、cat 12.4%、deer 17.5%、dog 4.9%、frog 7.5%、horse 3.9%、ship 18.9%、truck 5.3%，覆盖全部 10 类，边缘熵 2.127（接近均匀 2.303），但仍有偏向（ship/bird/deer 偏多，automobile/horse 偏少），且平均置信度只有 0.647。说明无条件 VAE 先验样本能覆盖多类但语义边界弱、类别分布不可控——这仍是附加题引入条件生成模型的动机。

### 4.3 生成样本与重构可视化

**无条件先验样本（100 张，10×10）：**

![VAE 采样](results/figures/fig_samples_vae.png)

样本覆盖了不同颜色和大致类别（红/蓝背景、动物躯干、车辆轮廓等），但普遍模糊，存在明显“平均脸/平均物体”现象。原因包括：

1. **像素独立 Bernoulli 似然 + 高斯潜变量**：给定 $z$ 时各像素条件独立，模型对后验不确定的细节取条件期望，导致边缘平滑（mode averaging / blur）；
2. **KL 瓶颈**：128 维潜变量被 KL 正则压缩到约 33 nats，只能编码低频语义与大尺度颜色，无法保留细节纹理；
3. **架构与训练轮数**：4 层卷积编码/解码器在 32×32 上有效感受野有限；50 轮训练虽已收敛，但 VAE 在此规模下的固有模糊问题无法仅靠延长训练消除（β 消融亦验证了这一点）。

**测试集重构（每类一张，上排真实，下排后验均值重构）：**

![VAE 重构](results/figures/fig_reconstructions.png)

- 主体颜色与轮廓保持较好：如红色汽车、白色马、蓝色船、绿色背景青蛙等；
- 分类别语义基本保留，说明 $z$ 学到了类别相关的低频特征；
- 细节（车厢/车窗、动物五官、草地纹理、卡车文字）几乎完全丢失，SSIM 仅 0.612。

### 4.4 潜变量插值与遍历

**潜变量插值**（飞机与猫两张测试图像的编码均值之间线性插值 8 步）：

![潜变量插值](results/figures/fig_interpolation.png)

插值轨迹连续平滑：背景由灰绿色逐步变为浅色，主体从飞机轮廓过渡到猫的形状，说明后验均值之间在潜空间中的线性路径能解码为语义渐变（中间为两端的平均模糊结果）。

**潜变量单维遍历**（围绕一张测试汽车的编码均值，对活跃度最高的 8 个维度分别取 $-2\sim+2$，其余维度固定）：

![潜变量遍历](results/figures/fig_latent_traversal.png)

- 不同维度对应不同因素：如 `z[48]` 控制背景色（蓝→黄），`z[22]` 控制主体形状/大小，`z[92]`/`z[62]` 控制亮度与局部形状；
- 说明学到的潜表示具有一定的解耦性（颜色、背景、形状），但不同于 β-VAE 追求的全解耦，多数维度仍存在一定纠缠；
- 部分高方差维度视觉变化较弱，反映潜变量存在冗余/相关。

**活跃单元与逐维 KL**：

![活跃单元](results/figures/fig_active_units.png)

左图按平均 KL 排序：前 25 维贡献了绝大部分 KL，30 维以后迅速衰减到接近 0；右图 $\mathrm{Var}(\mathbb{E}[z_i|x])$ 显示 69/128 维超过 0.01 阈值。说明“有效潜变量数”远小于名义维度 128，这是 VAE 中常见的维度冗余现象。

### 4.5 β 消融

保持网络结构、数据与训练设置不变，仅改变 $\beta$，训练 25 epochs（与主实验 50 epochs 的差异主要在小数点后，见下表的 $\beta=1$ 行与主实验对比）。结果如下：

| β | MSE↓ | PSNR(dB)↑ | SSIM↑ | KL(nats) | 活跃单元 | FID↓ | IS↑ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 0.00868 | 21.23 | 0.715 | 110.78 | 128/128 | 146.95 | 2.696 |
| 1 | 0.01353 | 19.22 | 0.604 | 32.59 | 110/128 | 171.56 | 2.435 |
| 4 | 0.02988 | 15.83 | 0.440 | 6.28 | 79/128 | 299.67 | 1.707 |
| 16 | 0.04889 | 13.70 | 0.383 | 1.57 | 3/128 | 353.38 | 1.549 |

![β 消融曲线](results/figures/fig_beta_ablation.png)

![β 消融样本](results/figures/fig_beta_samples.png)

分析：

1. **重建-生成权衡清晰**：随着 $\beta$ 从 0.1 增至 16，平均 KL 从 110.8 nats 骤降至 1.57 nats，重构 PSNR 从 21.23 dB 降至 13.70 dB，SSIM 从 0.715 降至 0.383，FID 从 146.95 恶化到 353.38，IS 从 2.696 降至 1.549。较小的 $\beta$ 允许潜变量携带更多信息（更高“码率”），从而保留更多细节、改善重构和样本质量；较大的 $\beta$ 强迫后验贴近标准正态先验，激活维度被抑制。
2. **后验塌缩诊断**：$\beta=16$ 时仅 3/128 个潜变量活跃，KL≈1.57 nats；样本基本退化为与 $z$ 无关的模糊平均图像，重建也接近全数据集平均颜色。$\beta=4$ 已出现明显信息丢失（KL 6.28，FID 299.7）。活跃单元随 $\beta$ 单调下降（128→110→79→3）与 KL 趋势一致，说明限制潜变量容量是 β 起作用的机制。
3. **对主实验选择的说明**：主任务采用标准 ELBO（$\beta=1$）作为基础 VAE；若以本实验的 FID/PSNR 为标准，$\beta=0.1$ 在本设置下更优（FID 146.95 vs 171.56），说明 $\beta$ 是一个重要的超参数。但 $\beta$ 过小会使后验偏离先验，增加 $q(z)$ 与 $p(z)$ 的不匹配，生成多样性/先验采样稳定性需结合更大范围实验权衡（本实验限定 $\beta\ge0.1$ 即为此考虑）。
4. **与文献一致**：β-VAE 的经典结论是在解耦/正则与重建质量之间存在权衡；本实验在生成质量（FID/IS）上也观察到了同样的单调趋势，且过大的 $\beta$ 直接导致后验塌缩。

### 4.6 潜变量维度消融与二维潜空间

固定 $\beta=1$、架构与训练设置，仅改变潜变量维度 $d\in\{2,8,32,128,256\}$，各训练 25 epochs。主实验的 $d=128$（50 epochs）可作更长训练参考：

| 潜变量维度 d | 活跃单元 | MSE↓ | PSNR(dB)↑ | SSIM↑ | KL(nats) | FID↓ | IS↑ | 类别覆盖（模糊鲁棒） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2/2 | 0.03335 | 15.36 | 0.427 | 6.39 | 309.07 | 1.778 | 6/10 |
| 8 | 8/8 | 0.02138 | 17.32 | 0.507 | 16.96 | 190.73 | 2.186 | 10/10 |
| 32 | 30/32 | 0.01368 | 19.22 | 0.602 | 31.63 | 167.93 | 2.508 | 10/10 |
| 128 | 125/128 | 0.01370 | 19.18 | 0.600 | 32.03 | 173.03 | 2.391 | 10/10 |
| 256 | 11/256 | 0.02048 | 17.46 | 0.518 | 18.92 | 214.92 | 1.914 | 8/10 |
| 128（主实验，50 epochs） | 69/128 | 0.01303 | 19.42 | 0.612 | 33.16 | 160.59 | 2.575 | 10/10 |

![潜变量维度消融](results/figures/fig_latent_ablation.png)

![不同潜变量维度样本](results/figures/fig_latent_samples.png)

分析：

1. **容量不足（$d=2,8$）**：2 维时 PSNR 仅 15.36 dB、FID 309.07、IS 1.778，类别覆盖仅 6/10，样本主要呈现颜色/背景等极粗粒度信息；8 维有所改善（PSNR 17.32、FID 190.73）但仍明显不足；说明潜变量瓶颈限制了信息量。
2. **收益饱和（$d=32\sim128$）**：32 维已经达到 PSNR 19.22、FID 167.93、IS 2.508，与 128 维（19.18/173.03/2.391）基本相当（差异在单次实验波动范围），而参数量与 KL 使用未显著增加；主实验 50 epochs 的 128 维进一步把 FID 降到 160.59、PSNR 19.42，说明在 32–128 维区间继续加维收益很小，主要靠训练更充分。
3. **过大反而退化（$d=256$）**：在相同 25 epochs 与标准 ELBO 下，256 维仅有 **11/256** 活跃（KL 18.92），PSNR 17.46、FID 214.92、IS 1.914，甚至弱于 32/128 维。其原因是 KL 对每个维度都在向先验施压，高维空间的冗余维度更容易被压到 KL≈0，同时优化更困难（与 CVAE-naive 的后验塌缩同源）；说明潜变量维度并非越大越好，需要配合 β、训练轮数或 warm-up/free bits 等策略。
4. **2D 潜空间可视化**（$d=2$ 模型）：

![2D 潜空间](results/figures/fig_latent2_space.png)

左图验证集后验均值按类别着色：同类样本在二维平面上形成一定区域聚集，但不同类别高度重叠（2 维不足以分离 10 类细粒度语义）；右图对 $z_1,z_2\in[-3,3]$ 网格解码：随着二维坐标移动，背景颜色、主体明暗/大小平滑变化，体现 VAE 的解码器将潜空间映射为连续的“颜色/形状流形”，但缺少清晰物体细节，与 FID 较高一致。

**小结**：在 CIFAR-10 上，32–128 维潜变量足以覆盖主要信息；主实验选择 128 维是容量与稳定性的折中；更大维度需要更仔细的训练稳定化（如 warm-up/free bits）。

---

## 5. 附加题 1：条件生成网络与对比分析

### 5.1 CVAE 训练诊断与修复过程

标准 CVAE 在本次设置下并不能直接得到良好的类条件生成。我们按“发现问题 → 定位原因 → 针对性修复”的过程进行了三组训练（除特别说明外：latent=128，batch=128，Adam lr $10^{-3}$，余弦退火）：

| 版本 | epochs | 稳定化设置 | PSNR(dB)↑ | SSIM↑ | KL(nats) | 活跃单元 | FID↓ | 条件准确率（干净/模糊鲁棒）↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CVAE-naive（标准 ELBO） | 50 | 无 | 16.84 | 0.487 | 13.23 | 6/128 | 206.08 | 17.8% / — |
| CVAE-warmup（诊断用） | 25 | KL warm-up + free bits 0.25 | 20.40 | 0.668 | 53.87 | 128/128 | — | 16.5% / — |
| **CVAE-final** | 50 | warm-up + free bits 0.25 + GRL($\lambda_{\text{adv}}=1$) | **20.44** | **0.671** | 53.69 | **128/128** | **144.69** | 18.8% / **59.1%** |

**（1）现象：后验塌缩（posterior collapse）.** 直接用标准 CVAE ELBO 训练 50 轮后，128 维潜变量中仅有 **6 维活跃**（$\mathrm{Var}(\mathbb{E}[z|x])>0.01$ 的维度），平均 KL 仅 13.23 nats；重建 PSNR 仅 16.84 dB、SSIM 0.487，FID 206.08、IS 1.877，条件准确率 17.8%。原因在于：解码器同时收到 $z$ 与类别嵌入 $e_y$，在训练早期 $e_y$ 已能解释类别，$q(z|x,y)$ 中大部分维度对降低重建误差贡献很小，KL 项把它们压回先验（KL≈0），解码器进一步忽略 $z$，形成塌缩的局部最优。表现是样本模糊、多样性受限且类别控制弱。

**（2）第一步修复：KL warm-up + free bits.** 采用两项标准稳定化技术：

- **KL warm-up**：训练前 10 轮将 $\beta_{\text{eff}}$ 从 0 线性升到 1，让模型先利用 $z$ 学习重建、再逐步施加 KL 约束；
- **Free bits**：对每个潜变量维度，KL 惩罚取 $\max(\mathrm{KL}_j, \lambda)$（$\lambda=0.25$ nats），允许每个维度自由使用最多 0.25 nats 而不受惩罚，从而防止维度被过早压到先验（记录与评估仍使用未截断的真实 KL，保证可比性）。

结果：活跃单元恢复为 **128/128**，KL 升至 53.87 nats，PSNR 提升到 20.40 dB、SSIM 0.668（甚至优于同轮数无条件 VAE 的 19.22 dB/0.604）；但**条件控制仍未生效**：条件准确率仅 16.5%，生成样本类别分布仍偏向 `cat`（69.2%）。原因在于修复塌缩后 $z$ 变得高度信息化，它同时编码了类别与类内变化；解码器可以直接从 $z$ 获得类别，于是忽略类别嵌入 $y$（“标签旁路”）。此时 CVAE 退化为一个普通的无条件 VAE，只是多了一个未被使用的输入。

**（3）第二步修复：梯度反转的类不变性正则（GRL）.** 为了让分类信息只能通过标签 $y$ 进入解码器，我们在 CVAE 的 $\mu$ 上加一个辅助线性分类头 $h_\psi(\mu)\to y$，并用梯度反转层（Ganin & Lempitsky, 2015）连接：
$$\mathcal{L}=\mathcal{L}_{\text{ELBO}}+\lambda_{\text{adv}}\,\mathrm{CE}\big(h_\psi(\mathrm{GRL}(\mu)),\,y\big),\qquad \lambda_{\text{adv}}=1.0.$$
前向传播时 GRL 是恒等映射；反向传播时梯度乘以 $-1$。因此辅助头正常学习从 $\mu$ 预测类别，而编码器收到反向梯度、被推着**移除 $\mu$ 中的类别信息**；解码器为了重建不同类别的图像，只能依赖类别嵌入 $e_y$。训练日志显示辅助分类器准确率降至约 13.4%（接近 10% 随机水平），验证了 $\mu$ 的类别信息被抑制；而用错误标签解码会使整图重建 NLL 平均增加约 68 nats（1753.3→1821.8），同一 $z$ 换不同标签的解码输出差异也明显增大——说明标签条件被真正使用。最终 50 轮训练得到 **CVAE-final**：128/128 活跃，PSNR 20.44 dB、SSIM 0.671，FID 144.69、IS 2.560±0.222，模糊鲁棒分类器下的条件准确率 **59.1%**（随机基线 10%）。

### 5.2 CVAE 生成结果

**类别条件样本（每行一个类别，每行 10 张）：**

![CVAE 条件样本](results/figures/fig_cvae_samples.png)

从上往下依次为 airplane、automobile、bird、cat、deer、dog、frog、horse、ship、truck。可以看到：

- 类别条件产生了清晰的视觉差异：airplane 行多为蓝/青色天空+浅色机身；automobile/truck 行出现红色车身与深色地面；bird/deer/frog 行偏绿色草地背景；cat/horse 行为棕色动物形态；ship 行多为蓝色横向船体；说明标签 $y$ 已经有效控制生成内容；
- 同类别内部仍有颜色、姿态、背景的多样性（类内 Inception 特征多样性 0.244，整体多样性 0.259）；
- 图像仍然偏模糊，原因与无条件 VAE 相同：像素独立 Bernoulli 似然 + 高斯潜变量瓶颈（固定 32×32 生成、50 epochs）。CVAE 改善的是**可控性与类别相关细节**，并没有从根本上解决 VAE 的模糊问题。

**类内潜变量插值（固定类别，对两张同类测试图像的后验均值做 8 步插值）：**

![CVAE 类内插值](results/figures/fig_cvae_interpolation.png)

固定类别后，插值过程中类别语义保持一致（飞机的蓝白天空、马的棕色形态），变化的是姿态/背景等类内因素，说明 CVAE 中 $z$ 主要编码类内变化，类别由 $y$ 提供。

**同一潜变量、不同类别标签的解码效果：**

![CVAE 标签作用](results/figures/fig_cvae_label_effect.png)

固定同一个 $z$，依次替换 10 个标签 $y$，解码图像的类别相关形态与颜色随标签变化而改变，直接验证了 GRL 修复后“类别由 $y$ 控制、风格/姿态由 $z$ 控制”的解耦行为。

**定量指标与比较：**

| 模型 | FID↓ | IS↑ | PSNR(dB)↑ | SSIM↑ | 活跃单元 | 条件准确率（模糊鲁棒）↑ | 预测类别边缘熵↑ | 覆盖率（>1%） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 无条件 VAE | 160.59 | 2.575±0.048 | 19.42 | 0.612 | 69/128 | 10%（随机基线，无条件） | 2.127 | 10/10 |
| CVAE-final | 144.69 | 2.560±0.222 | 20.44 | 0.671 | 128/128 | **59.1%** | 2.267 | 10/10 |

- **可控性**：CVAE 条件准确率 59.1%，远超随机 10%；无条件 VAE 无类别输入，生成样本类别分布只能被动由先验决定（模糊鲁棒分类器下虽覆盖全部 10 类，但分布受样本质量影响，且无法指定类别）。
- **生成质量**：CVAE 的 FID 144.69 略优于 VAE 160.59；IS 基本持平（2.560 vs 2.575，CVAE 方差更大，反映其按类生成后被分类器置信度差异影响）；重构 PSNR/SSIM 更高（得益于 128 个活跃潜变量与更强的类别信息通路），但样本仍明显模糊。
- **分类器偏差警示**：干净分类器给 CVAE 的条件准确率只有 18.8%、给 VAE 的预测分布严重偏向 `cat`；但我们验证了同一干净分类器在 $\sigma=2$ 高斯模糊的真实 CIFAR 测试图像上准确率仅 19.2%、66.1% 预测为 `cat`。这证明低分主要来自分类器对模糊图像的偏置，而不是 CVAE 完全没有类别控制；模糊鲁棒分类器与下方的 Class-FID 矩阵提供了更公平的证据。

**Class-FID 矩阵（不依赖分类器的类别可控性验证）：**

| 模型 | 对角平均 FID↓ | 非对角平均 FID | 对齐度 $\Delta$↑ | 最近类别匹配率↑ |
| --- | --- | --- | --- | --- |
| 无条件 VAE | 214.33 | 214.34 | 0.01 | 0.10（随机水平） |
| CVAE-final | 192.35 | 214.87 | **22.52** | **0.50** |

![Class-FID 矩阵](results/figures/fig_class_fid.png)

- 无条件 VAE 忽略标签，每一行都是同一组随机 $z$ 对应不同“请求标签”生成的同分布样本，因此对 10 个真实类别的 FID 几乎完全相同（对齐度约 0.01、匹配率 0.10=1/10），直接证明它没有类别控制能力；
- CVAE 的对角 FID 平均比非对角低 22.5，5/10 个请求类别的最近真实类别就是自身（ship、automobile、deer、dog 等；bird/frog/horse 因模糊被 Inception 特征拉向 cat，说明其类别语义在像素层面仍不够清晰）；这一结果与模糊鲁棒分类器的 59.1% 条件准确率相互印证：**CVAE 确实学到了类别条件，但受 VAE 模糊性限制，类别边界仍不锐利**。

### 5.3 Conditional GAN 扩展对比

为了与 VAE 的模糊样本形成直接对比，我们额外实现并训练了 Conditional DCGAN（结构见 2.5 节：生成器 1.26M 参数、判别器 1.72M 参数，总参数 2.98M，40 epochs，耗时约 155 s）。

**训练过程：**

![cGAN 训练曲线](results/figures/fig_cgan_loss.png)

- 判别器 hinge loss 从 1.35 上升到约 1.9 后震荡，生成器损失从 1.04 降到约 0.33；
- 判别器对真实样本的“判真率”从 0.47 降至约 0.34，对伪造样本的“判假率”约 0.71–0.89；两者都偏向负类，说明谱范数+hinge 下判别器输出尺度/训练处于震荡状态，GAN 的对抗训练在 40 epochs 内未达到理想的纳什平衡。与 VAE 有明确验证 ELBO 不同，GAN 缺乏可靠的模型选择指标，只能依赖 FID/IS 与可视化，训练稳定性明显更差。

**条件生成样本（每行一个类别）：**

![cGAN 条件样本](results/figures/fig_cgan_samples.png)

- 与 VAE/CVAE 的“模糊平均”不同，cGAN 样本具有明显更锐利的边缘、纹理、高对比度色块（如红/蓝车身、蓝白船体、草地绿色等），图像看起来更“像照片/有细节”；
- 但同时存在明显的结构性伪影、局部扭曲、不合理组合（例如断开的轮廓、杂乱的纹理块），部分样本语义混乱；类别行能看到一定倾向（ship 行多蓝/白，truck/automobile 行多红/黑车形，bird/deer/frog 行偏绿），但类别语义的纯净度不如 CVAE 的强类别颜色控制；
- 类内潜变量插值图：

![cGAN 插值](results/figures/fig_cgan_interpolation.png)

固定类别后对 $z$ 线性插值，样本在保持类别大致倾向的同时发生形态/颜色变化；由于 GAN 的 $z$ 空间没有显式概率先验匹配约束，插值路径不保证平滑语义。

**定量指标：**

| 指标 | cGAN |
| --- | --- |
| FID↓ | **87.59** |
| IS↑ | **3.423±0.153** |
| 特征多样性↑ | 0.354（类内 0.337） |
| 条件准确率（干净分类器）↑ | 31.8% |
| 条件准确率（模糊鲁棒分类器）↑ | 37.5% |
| 判别器真实样本判真率 / 伪造样本判假率（末轮） | 0.34 / 0.74 |
| Class-FID 对角 / 非对角 | 148.9 / 173.2 |
| Class-FID 对齐度 / 最近类别匹配率 | 24.2 / 0.20 |

- **质量**：cGAN 的 FID 87.59 和 IS 3.42 显著优于 VAE（160.59 / 2.58）与 CVAE（144.69 / 2.56），样本的多样性与 Inception 特征多样性也更高（0.354 vs 0.259–0.268）；说明对抗训练更擅长生成高频纹理与锐利边缘；
- **可控性**：条件准确率 37.5%（模糊鲁棒）低于 CVAE 的 59.1%，Class-FID 最近类别匹配率仅 0.20（多数类别的特征分布靠近 cat/frog），说明该 cGAN 的类别条件学习不够干净，生成结构存在伪影；Class-FID 对齐度 24.24 与 CVAE 的 22.52 接近，但绝对值受整体 FID 更低影响；
- **训练特性**：GAN 无显式似然/ELBO，无法用验证集损失选择模型；对抗损失震荡、对学习率/架构/随机性敏感，且本次在 CIFAR-10 上仅训练 40 epochs 仍有明显伪影与模式不稳定；VAE 训练目标稳定、收敛可监控，但受像素独立似然限制而模糊。

### 5.4 三种生成模型综合比较

综合对比三种模型（VAE 50 epochs，CVAE 50 epochs，cGAN 40 epochs，均使用同一 45k/5k 数据划分与同一 10k 测试集）：

| 模型 | 参数 | 重构 PSNR↑ | SSIM↑ | KL(nats) | 活跃单元 | FID↓ | IS↑ | 多样性↑ | 条件准确率（模糊鲁棒）↑ | 类别分布熵↑ | Class-FID 对角↓ | Class-FID 对齐度↑ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VAE（无条件） | 7.75M | 19.42 | 0.612 | 33.16 | 69/128 | 160.59 | 2.575 | 0.268 | 无类别控制（随机 10%） | 2.127 | 214.3 | 0.0 |
| CVAE（条件） | 8.03M | 20.44 | 0.671 | 53.69 | 128/128 | 144.69 | 2.560 | 0.259（类内 0.244） | **59.1%** | **2.267** | 192.35 | 22.52 |
| cGAN（条件） | 2.98M | — | — | — | — | **87.59** | **3.423** | **0.354**（类内 0.337） | 37.5% | 2.214 | **148.93** | **24.24** |

![样本对比](results/figures/fig_compare_samples.png)

![指标对比](results/figures/fig_compare_metrics.png)

![cGAN 对比](results/figures/fig_cgan_compare.png)

![类别分布与条件准确率](results/figures/fig_class_distribution.png)

![cGAN 与 CVAE 条件准确率](results/figures/fig_cgan_accuracy.png)

**（1）无条件 VAE vs 条件 VAE（附加题 1 核心对比）：**

- **可控性**：无条件 VAE 无法指定类别，先验样本的类别分布被动由模型学到的数据分布决定（模糊鲁棒分类器下覆盖 10 类但分布偏斜、边缘熵 2.127）；CVAE 通过标签条件化实现了明确控制：条件准确率 59.1%（随机 10%），Class-FID 对齐度从 0 提升到 22.52、最近类别匹配率从 0.10 提升到 0.50；
- **图像质量**：CVAE 的 FID 144.69 优于 VAE 160.59，重构 PSNR 20.44 vs 19.42、SSIM 0.671 vs 0.612（得益于 128 个全活跃潜变量与条件信息通路）；IS 基本持平（2.560 vs 2.575）；
- **相同点与局限**：两者都受像素独立似然 + 潜变量瓶颈的固有模糊影响，样本均缺少高频细节；CVAE 的条件生成仍不够锐利（CVAE 样本仍是模糊的类别平均形态）；
- **训练难度**：CVAE 并非“加个标签就能用”——我们实证了标准 CVAE 会塌缩、修复塌缩后又会标签旁路，最终需要 KL warm-up + free bits + 梯度反转类不变正则才能同时保持潜变量活跃与标签可控；这本身是条件生成模型设计中的重要经验。

**（2）VAE/CVAE vs Conditional GAN：**

- **清晰度与真实感**：cGAN 明显更锐利、FID 更低（87.59 vs 144.69/160.59）、IS 更高（3.42 vs 2.56）、样本多样性更高（0.354 vs 0.26）；这是 GAN 直接优化对抗损失、绕过逐像素似然导致的“模糊平均”的结果；
- **语义可控性与伪影**：cGAN 条件准确率（37.5%）低于 CVAE（59.1%），样本存在较多局部伪影/语义错乱，Class-FID 匹配率仅 0.20；VAE/CVAE 样本虽然模糊，但结构更“平滑平均”、类别控制更稳定，且训练有明确 ELBO 曲线可监控；
- **训练稳定性与评估**：VAE/CVAE 有可优化的对数似然下界与验证集 ELBO，可做稳定的模型选择；cGAN 的对抗损失震荡（判别器准确率异常、真实判真率低），缺乏直接似然，超参与训练轮数敏感，容易模式崩塌/产生伪影，需要更长时间（通常 >100 epochs）、更强的正则或更强的条件判别器（如 projection discriminator）才能改善；
- **结论**：若要“更真实、更锐利”的样本，cGAN/diffusion 路线更优；若要“稳定训练 + 明确类别可控 + 可解释潜空间”，CVAE 更合适；两者代表生成模型中“似然驱动/变分推断”与“对抗驱动/隐式分布匹配”的典型差异。本作业要求的条件生成网络，CVAE 已完整实现并与第一题 VAE 做了系统对比；cGAN 作为补充进一步展示了清晰度–稳定性–可控性的权衡。

---

## 6. 附加题 2：问题定义、方法调研与方案设计

### 6.1 问题定义：ViTac-Gen —— 图像驱动的个性化触觉图形生成

**背景与动机.** 视障人群获取视觉信息（教材插图、地图、图表、日常照片）主要依赖触觉图形（tactile graphics，如盲文压印/凸点纸、3D 打印浮雕、可刷新触觉显示器）。传统触觉图形主要靠人工转译或简单图像处理（边缘检测 + 分割 + 二值化），存在三个痛点：(1) 从复杂自然图像中“保留什么、省略什么”依赖语义重要性判断，人工成本高；(2) 触觉可读性受物理约束（最小线宽、线间距、连通性、触摸可分辨的高度层级、整体复杂度），视觉上合理的图像直接转成触觉往往“糊成一团”；(3) 触觉阅读高度个性化，同一幅图对不同用户的难度不同。

**问题定义.** 给定一张自然图像 $I$、任务/场景信息 $t$（教材插图、地图、图表、照片等）与用户/设备配置 $u$（输出设备类型与分辨率、触觉偏好、难度等级、是否处于学习早期），生成一张**触觉高度图** $H\in[0,h_{\max}]^{H\times W}$（可输出多级高度：如背景 0 mm、细节 0.4 mm、次要物体 0.8 mm、主体 1.0 mm；也可退化为二值压印模板），并可选输出矢量轮廓 $V$、压印 PDF/3D 浮雕文件。目标：

$$
\max_{H}\ p(H\mid I,t,u)
\quad \text{s.t.}\quad C(H,d)\le 0,\quad \mathrm{Sem}(H,I)\ge \tau,
$$

其中 $C(H,d)$ 是设备相关的触觉可读性约束（线宽/间距/密度/连通性/高度差），$\mathrm{Sem}(H,I)$ 衡量语义与空间布局保真度。**这是一个图像生成问题**：输出本质上是具有语义层级的高度图/多通道图像（以及可由其提取的矢量结果），但评价标准从“视觉真实感”转向“触觉可读 + 语义可辨 + 个性化适配”。

**关键挑战：**

1. 跨模态信息压缩：触觉空间分辨率远低于视觉，需要选择性地抽象轮廓、层次、纹理；
2. 触觉物理约束：最小特征尺寸、线间距、高度分辨阈值、避免孤立小点与过度拥挤；
3. 语义-布局保真：生成图需保持源图像的空间关系（不能像文生图那样“另画一张”）；
4. 个性化与任务依赖：数学图、地图、插图的最优简化策略不同，不同触觉敏感度/阅读策略的用户偏好的高度与复杂度不同；
5. 数据稀缺：缺少大规模“自然图像–专家触觉图”配对数据；
6. 评价困难：自动指标不能替代盲人/视障用户的真实识别与理解测试。

### 6.2 现有方法与策略调研

| 路线 | 代表工作/方法 | 优点 | 局限 |
| --- | --- | --- | --- |
| 传统图像处理管线 | Canny 边缘 + 阈值/分割 + 轮廓简化 + 矢量化；Krufka 等人提出按层级提取关键轮廓并赋不同高度（2007）；Ellwanger 等经典流程；地图/STEM 图形半自动工具 | 可解释、可控、可生成矢量/压印文件；无需训练数据 | 语义理解弱，复杂自然图像易拥挤或丢失主体；参数需人工调；无法个性化学习 |
| 判别式深度模型 | 显著目标检测（PiCANet 等）+ Mask R-CNN/语义分割选主体；Pix2Pix/U-Net++ 用于图表/曲线到触觉图翻译（2025）；Depth Anything V2 深度估计辅助 2.5D 浮雕 | 端到端、语义分割与布局能力较强；速度快 | 依赖配对数据；通常输出单一二值/灰度模板；不显式保证触觉约束；缺少生成多样性 |
| 生成式模型 | **TactileNet**（Khan 等，arXiv:2504.04722, 2025）：基于 Stable Diffusion + LoRA/DreamBooth 的文本→触觉图生成，构建 32,000 张（7,050 高质量）66 类数据集，专家评估 92.86% 符合触觉规范；图表/医学影像触觉化管线；RainbowTact 保留颜色信息（2024）；ASSETS 2025 对 GenAI 触觉图开展用户评估 | 可生成高质量、规范化的二维触觉模板，支持文本定制与规模化 | 主要是**文本→图标式模板**，不保证与具体源图像的空间对应；规范符合度依赖后处理/筛选；个性化不足；通常只输出二值模板 |
| 生成高度场/3D 触觉 | **TactStyle**（Faruqi 等，CHI 2025）：微调 Stable Diffusion/SDEdit 与 VAE 解码器，从纹理图生成表面高度场用于 3D 打印；ASSETS 2025 多介质触觉图系统用深度估计生成 2.5D 浮雕 | 直接生成可制造高度场/浮雕，真实触感可测 | 面向材质表面微纹理（木纹、岩石等），非“语义对象级”触觉图形；不处理语义筛选与触觉规范约束 |
| 可控生成与约束优化 | ControlNet（Zhang 等，2023）、SDEdit（Meng 等，2021）、分类器引导（Dhariwal & Nichol, 2021）、LoRA（Hu 等，2021）、DreamBooth（Ruiz 等，2023）、DPO（Rafailov 等，2023）、可微渲染/距离变换优化 | 可提供边缘/布局/深度/文本多条件控制；LoRA 低成本个性化；DPO 做偏好对齐；距离变换可构造可微几何约束 | 尚未针对触觉物理约束系统设计；多约束组合与硬约束保证仍具挑战 |
| 触觉规范与用户研究 | BANA 触觉图形指南（2010）、各国盲文/触觉图形标准；ASSETS 2025 盲人专业人员对比评估；GenAI 触觉无障碍综述（2025） | 提供了线宽/间距/复杂度等经验规则与评价维度 | 规范因设备/用户而异；系统化自动遵守与个性化仍待解决 |

**调研结论（研究空白）：**

1. 现有生成式工作（TactileNet 等）以文本到二维触觉模板为主，**输入源图像的空间对应关系**弱，且规范符合性多靠后处理筛选，缺少“在生成过程中/生成后由可微约束保证可读性”的机制；
2. 现有高度场生成（TactStyle、2.5D 浮雕）侧重表面纹理/深度，不解决**语义重要性筛选、多级高度层级与个性化**；
3. 触觉图形评价仍以专家评分/SSIM 为主，缺少**以视障用户识别/理解为核心**的闭环与个性化适配；
4. 尚无把**语义解析、条件扩散、触觉物理约束、用户偏好反馈**统一到一个系统中的工作。ViTac-Gen 正针对这些空白。

### 6.3 方法设计

系统框架如图：

![ViTac-Gen 框架](results/figures/fig_bonus2_framework.png)

**Stage 0 输入与用户建模.** 输入自然图像 $I$、任务类型 $t$、用户配置 $u$（设备：压印机/3D 打印/触觉显示器及物理 DPI、线宽极限；用户偏好：复杂度、粗细、风格；难度档位）。

**Stage 1 多模态语义解析与重要性分层.**

- 用 SAM（Kirillov 等，2023）得到候选区域掩码 $\{M_k\}$；用 Depth Anything V2（Yang 等，2024）估计深度 $D$；用显著性模型（如 PiCANet，Liu 等，2018）得到显著性 $S$；用 CLIP 图文对齐打分区域与任务文本的相关性。
- 计算区域重要性分数：
  $$\alpha_k = w_1 S_k + w_2 D_k + w_3 \mathrm{Area}_k + w_4 \mathrm{CLIP}(M_k,T) + w_5 \mathrm{OCR/text}_k,$$
  根据触觉复杂度预算（由用户/设备决定保留区域数上限 $K$）选择前 $K$ 个区域，避免过度拥挤；
- 输出：语义布局图 $L$（区域类别/层级）、文本提示 $T$、每区域的重要性与深度层级（用于后续高度分层）。

**Stage 2 条件扩散生成多高度触觉图.**

- 以预训练潜在扩散模型（LDM，Rombach 等，2022）+ ControlNet 分支为基础；条件包括：(a) 源图像边缘/轮廓图 $E$（保证空间对应），(b) 语义布局图 $L$，(c) 文本提示 $T$；
- 生成目标为多级高度图 $H$（可表示为 $K$ 个语义层级的合成，或连续高度场），其中高度层级由重要性/深度先验初始化：主体 $1.0$ mm、次要物体 $0.6$ mm、细节轮廓 $0.3$ mm，背景 $0$ mm（支持参数化调整）；同时可切换输出二值压印模板（通过阈值/层级投影）；
- 在少量专家触觉图数据上使用 LoRA 微调（以及需要时的 DreamBooth 式少量样本适配），以保留基础模型先验、降低数据需求。

**Stage 3 触觉可读性约束模块（核心创新）.**

定义设备相关的可读性约束集合 $C(H,d)$：

1. **最小线宽** $w(H)\ge w_{\min}(d)$（如压印 $\ge1.0$ mm；触觉显示器 $\ge0.8$ mm）；
2. **最小间距** $s(H)\ge s_{\min}(d)$（不同笔画/连通分量之间，如 $\ge1.5\sim2.0$ mm）；
3. **覆盖率/密度** $\rho(H)\le\rho_{\max}$（如每 $4\times4$ mm 单元内凸起面积不超过 30%–35%，防拥挤）；
4. **连通性与最小面积**：去除小于 $A_{\min}$ 的孤立点；
5. **高度层级差**：相邻语义层级高度差 $\Delta h\ge0.2\sim0.4$ mm（触觉可分辨阈值）；
6. **语义-布局对齐**：生成轮廓与源图重要区域/边缘的 Chamfer 距离与区域覆盖约束。

构造**可微约束损失**（用距离变换 $D(x)$ 近似线宽/间距：笔画内部最大距离变换值对应半宽；连通分量间最小距离；用高斯卷积核估计局部密度）：

$$
\mathcal{L}_{\text{tac}}(H)=\sum_m \lambda_m\,\mathbb{E}\left[\max(0, g_m(H))\right]^2,
$$

其中 $g_m(H)$ 为第 $m$ 类约束的违反量（如 $w_{\min}-w(H)$、$s_{\min}-s(H)$、$\rho(H)-\rho_{\max}$）。用途有三层：

- **约束感知引导**：训练轻量级约束评分器 $f_\psi(H)$ 预测违规热图（用程序化违规样本监督），在扩散采样中按 classifier-guidance 方式加入 $\nabla_H \mathcal{L}_{\text{tac}}$ 或利用评分器引导；
- **候选重排**：对多个候选按“语义得分 − 约束违规”排序；
- **确定性修复/投影**：最后经过可解释的几何后处理（形态学开闭运算保证线宽/间距、连通分量合并、轮廓矢量化与曲线简化、层级量化），**硬性保证输出满足物理约束**，并生成 SVG/压印 PDF/3D 浮雕。

**Stage 4 个性化与闭环反馈.**

- 生成 $K$ 个难度档位（如细节级别 1–3）的候选；用户完成任务或选择/修正后，收集偏好对 $(H_a\succ H_b)$；
- 训练奖励模型 $r_\eta(H,u,t)$，用 DPO 更新轻量级用户适配器（按用户/用户群组保存 LoRA 增量），逐步适配线宽偏好、复杂度、抽象风格；
- 输出**不确定性/歧义标记**（集成模型方差或约束评分器的低置信区域），对拥挤/歧义区域给出简化建议或配套音频描述，形成“人机协同”而非全自动替代。

**训练目标（分阶段）.**

$$
\mathcal{L}=
\mathcal{L}_{\text{diff}}
+\lambda_{\text{sem}}\mathcal{L}_{\text{sem}}
+\lambda_{\text{tac}}\mathcal{L}_{\text{tac}}
+\lambda_{\text{pref}}\mathcal{L}_{\text{DPO}},
$$

- 第一阶段：在合成/程序化触觉数据上预训练 $\mathcal{L}_{\text{diff}}+\lambda_{\text{sem}}\mathcal{L}_{\text{sem}}$（布局/边缘/分区一致性：CLIP 相似度、分割区域对齐、源图边缘 Chamfer 距离）；
- 第二阶段：少量专家触觉图 LoRA 微调 + 引入 $\mathcal{L}_{\text{tac}}$ 约束引导与修复；
- 第三阶段：小规模视障用户偏好数据上 DPO 个性化。

### 6.4 可行性分析

**数据可行性.**

- 无大规模“自然图像–触觉图”配对数据是最大限制，但可分层缓解：
  1. 利用 **TactileNet 数据集**（32,000 张、7,050 高质量、66 类，2025 年公开）进行触觉风格/规范预训练；
  2. 用 COCO/ADE20K/OpenImages + SAM/Depth Anything/显著性模型自动构建“源图语义布局”，再用程序化触觉渲染规则（线宽/间距/层级规则）合成弱配对训练数据（几千到几万对），学习“视觉→触觉抽象”映射；
  3. 邀请触觉图形专家制作 300–500 对高质量真实图像–触觉图用于微调与测试（成本可控）；
  4. 用户偏好数据来自 20–30 名视障用户的可用性研究（每人 20–30 次选择，约 600 对偏好）。

**技术可行性.**

- 条件扩散 + ControlNet + LoRA 微调在单张 24–48GB GPU 上可完成（基础模型可选用 SD 1.5/2.1 或较小扩散模型；若需完全离线可换用从零训练的 LDM）；
- 距离变换/形态学/连通分量等约束计算在 CPU/GPU 上毫秒级；矢量化与压印 PDF 生成有成熟工具链；
- 用户偏好适配用 LoRA + DPO 是成熟低资源方案；
- 风险与缓解：
  - *合成到真实差距*：混合预训练 + 领域自适应 + 专家少量微调；
  - *过度简化丢语义*：重要性加权、多难度候选、用户反馈闭环；
  - *设备差异*：约束参数化（$w_{\min},s_{\min},\rho_{\max},h_{\max}$ 由设备配置驱动），同一模型可切换输出模式；
  - *用户研究方差*：采用被试内设计、预注册任务与分析、足够样本量、盲法评定与定量+定性结合；
  - *伦理/安全*：定位为“辅助设计工具”，地图/医疗等高风险图形保留专家审核与用户确认；明确标注生成来源与不确定性；不替代人工触觉设计师。

**评价可行性.**

- 自动指标：约束违规率（线宽/间距/密度/连通性逐项统计）、语义/布局保真（CLIP 对齐、区域覆盖 IoU、边缘 Chamfer）、多样性；
- 人工/用户指标：视障用户物体识别准确率与耗时、图形理解/任务完成率、偏好排序、NASA-TLX 认知负荷、SUS 可用性；与人工触觉图、TactileNet 式基线、传统管线进行对照；
- 物理验证：压印/3D 打印样张的线宽/间距测量与触摸测试；
- 下游任务：在几何/科学图表/地图等学习任务中的即时理解与记忆效果。

**实施路线（9 个月示例）：**

| 阶段 | 时间 | 目标与交付 |
| --- | --- | --- |
| 数据与基线 | M1–M3 | 语义解析管线、合成数据生成、传统管线/TactileNet 复现基线 |
| 模型与约束 | M4–M6 | ControlNet-LDM 生成器、可微约束 + 修复模块、自动指标评估 |
| 个性化与用户研究 | M7–M8 | 专家数据微调、LoRA/DPO 个性化、20–30 人用户研究、物理打印验证 |
| 总结与迭代 | M9 | 失败案例分析、模型/约束修订、论文与工具发布 |

### 6.5 创新性分析

1. **任务与问题定义创新**：提出“图像驱动（image-grounded）+ 多级高度 + 触觉可读性约束 + 个性化”的触觉图形生成问题，输出可直接用于压印/3D 打印/触觉显示器的多高度高度图，而不仅是文本到二值图标模板；强调源图空间对应与语义可理解，而非视觉像素相似。
2. **方法创新**：
   - 将**可微触觉可读性约束**（线宽、间距、密度、连通性、层级差）引入扩散生成与几何投影，形成“生成 + 约束引导 + 确定性修复”的三重保障，解决生成式方法难以满足物理可读规范的问题；
   - 提出**语义重要性分层**驱动多高度层级（主体/次要/细节）的生成，而非简单边缘提取；
   - 提出**类条件解耦思路的无障碍迁移**：通过用户偏好/难度条件与 DPO/LoRA 实现个性化，既保语义又适配不同触觉能力（与主任务中 CVAE 条件控制研究相呼应）。
3. **评价创新**：建立以视障用户识别/理解与物理制造验证为核心、辅以约束违规率和语义/布局自动指标的评测协议；超越“专家打分 + SSIM”，并关注不确定性与失败案例。
4. **与已有工作的差异化**：
   - vs **TactileNet (2025)**：TactileNet 用文本提示 + LoRA/DreamBooth 生成触觉模板，规范符合性主要靠专家评估/筛选；ViTac-Gen 以源图像为条件保证空间布局，采用可微约束与修复保证可读性，支持多高度/3D 与个性化闭环；
   - vs **TactStyle (2025)**：TactStyle 面向材质表面高度场（木纹、岩石等微纹理），ViTac-Gen 面向语义对象级触觉图形与教学/地图/插图场景；
   - vs **传统管线**：引入语义重要性学习、扩散多样性候选与用户偏好适配，减少手调参数与人工转译成本；
   - vs **深度估计 2.5D 浮雕**：ViTac-Gen 增加语义筛选、多级高度层次和触觉可读性约束，避免“深度图直接压印”带来的视觉可读但触觉不可读问题。
5. **社会价值与可扩展性**：面向视障学生 STEM 教育、公共信息无障碍与文化参与；模型可输出矢量与打印文件，便于低成本部署到学校/图书馆的压印设备；框架也可迁移到其他“物理约束下的生成”问题（如可制造性约束的 3D 生成、盲文地图自动出版）。

### 6.6 局限与讨论

- 输出高度图对复杂自然图像仍需抽象取舍，可能丢失部分语义细节；需通过多候选与用户反馈缓解；
- 触觉偏好个体差异大，少量用户数据可能过拟合；跨语言/文化/设备的泛化需验证；
- 用户研究周期与成本较高，且自动化指标与真实触觉理解之间可能不一致，需要预先验证代理指标；
- 触觉图形的可访问性涉及伦理：应避免生成误导性地图/危险信息，保持专家审核和可追溯来源；
- 本方案不需要代码实现，以上给出完整的问题定义、调研、设计与可行性/创新性分析。

---

## 7. 总结

本实验完整完成了主任务与两个附加题：

1. **主任务（VAE）**：实现了卷积 VAE（约 7.75M 参数），在 CIFAR-10 的 45k/5k 分层划分上训练 50 epochs。测试集上重构 PSNR 19.42 dB、SSIM 0.612，KL 33.16 nats，128 维潜变量中 69 维活跃；从先验采样得到的新图像能覆盖主要类别/颜色，但整体模糊，FID 160.59、IS 2.575（真实测试集 IS 10.14）。通过潜变量插值、单维遍历、逐维 KL 和 2D 潜空间可视化分析了潜表示的可解释性；通过 β 消融（0.1/1/4/16）验证了重建-生成质量与 KL 的权衡及 β 过大导致的后验塌缩（β=16 仅 3/128 活跃，FID 353.4）；通过潜变量维度消融（2/8/32/128/256）发现 32–128 维已基本饱和，256 维在固定训练预算下反而因优化/塌缩变差。同时验证了逐像素 Bernoulli 似然是 VAE 模糊的根本原因之一。
2. **附加题 1（条件生成与对比）**：实现 CVAE 并发现、诊断、修复了两个关键问题——标准 CVAE 的后验塌缩（6/128 活跃）以及修复后的标签旁路；最终通过 KL warm-up + free bits + 梯度反转类不变正则训练出 128/128 活跃的 CVAE：条件准确率 59.1%（随机 10%）、Class-FID 对齐度 22.52、FID 144.69、PSNR 20.44 dB，实现了类别可控生成。进一步实现 Conditional DCGAN 作对比：FID 87.59、IS 3.423、多样性 0.354，样本明显更锐利，但存在伪影、条件准确率较低（37.5%）且训练不稳定。系统比较了 VAE、CVAE、cGAN 在清晰度、可控性、多样性、稳定性与训练目标上的差异。此外，针对辅助分类器在模糊图像上的偏差，训练了模糊鲁棒分类器（模糊测试准确率 74.8% vs 干净训练 19.2%）并引入 Class-FID 矩阵，使语义评估更可靠。
3. **附加题 2（问题定义与方案设计）**：提出并系统论证了 **ViTac-Gen：图像驱动的个性化触觉图形生成**问题，完成现有触觉图形/生成模型/可控扩散/约束优化的方法调研，设计了“多模态语义解析 → 条件扩散生成多高度触觉图 → 可微触觉可读性约束与确定性修复 → 用户偏好闭环（LoRA/DPO）”的四阶段框架，并从数据、算力、评价、风险与 9 个月实施路线论证可行性，从任务定义、方法、评估与社会价值等角度分析其创新性（与 TactileNet、TactStyle、传统管线及 2.5D 浮雕方法进行了明确区分）。

工程实现方面：全部代码模块化（`src/` 与 `scripts/`），提供可复现的批量实验、评估、作图脚本；13 项单元测试全部通过（含 KL、free bits、梯度反转、重参数化、SSIM/FID、数据划分等）。所有实验固定随机种子，测试集仅用于最终评估，模型选择基于验证集 ELBO（GAN 无验证指标，固定训练轮数）。

---

## 参考文献

1. Kingma, D. P., & Welling, M. (2014). Auto-Encoding Variational Bayes. *ICLR*. arXiv:1312.6114.
2. Rezende, D. J., Mohamed, S., & Wierstra, D. (2014). Stochastic Backpropagation and Approximate Inference in Deep Generative Models. *ICML*.
3. Higgins, I., et al. (2017). β-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework. *ICLR*.
4. Sohn, K., Lee, H., & Yan, X. (2015). Learning Structured Output Representation using Deep Conditional Generative Models. *NeurIPS*.
5. Goodfellow, I., et al. (2014). Generative Adversarial Nets. *NeurIPS*.
6. Mirza, M., & Osindero, S. (2014). Conditional Generative Adversarial Nets. arXiv:1411.1784.
7. Radford, A., Metz, L., & Chintala, S. (2016). Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks. *ICLR*.
8. Miyato, T., et al. (2018). Spectral Normalization for Generative Adversarial Networks. *ICLR*.
9. Heusel, M., et al. (2017). GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium. *NeurIPS* (FID).
10. Salimans, T., et al. (2016). Improved Techniques for Training GANs. *NeurIPS* (Inception Score).
11. Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE TIP*.
12. Kingma, D. P., Salimans, T., Jozefowicz, R., Chen, X., Sutskever, I., & Welling, M. (2016). Improved Variational Inference with Inverse Autoregressive Flow. *NeurIPS* (free bits concept).
13. Ganin, Y., & Lempitsky, V. (2015). Unsupervised Domain Adaptation by Backpropagation. *ICML* (gradient reversal).
14. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*.
15. Zhang, L., Rao, A., & Agrawala, M. (2023). Adding Conditional Control to Text-to-Image Diffusion Models (ControlNet). *ICCV*.
16. Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). High-Resolution Image Synthesis with Latent Diffusion Models. *CVPR*.
17. Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
18. Ruiz, N., et al. (2023). DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation. *CVPR*.
19. Meng, C., et al. (2021). SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations. *ICLR*.
20. Dhariwal, P., & Nichol, A. (2021). Diffusion Models Beat GANs on Image Synthesis. *NeurIPS*.
21. Rafailov, R., et al. (2023). Direct Preference Optimization: Your Language Model is Secretly a Reward Model. *NeurIPS*.
22. Kirillov, A., et al. (2023). Segment Anything (SAM). *ICCV*.
23. Yang, L., Kang, B., Huang, Z., Zhao, Z., Xu, X., Feng, J., & Zhao, H. (2024). Depth Anything V2. *NeurIPS*.
24. Liu, N., Han, J., & Yang, M.-H. (2018). PiCANet: Learning Pixel-Wise Contextual Attention for Saliency Detection. *CVPR*.
25. Li, T.-M., et al. (2020). Differentiable Vector Graphics Rasterization (DiffVG). *ACM TOG*.
26. Krufka, S. E., Barner, K. E., & Aysal, T. C. (2007). Visual to Tactile Conversion of Vector Graphics. *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, 15(2), 310–321.
27. BANA (2010). Guidelines and Standards for Tactile Graphics. Braille Authority of North America.
28. Khan, A., Choubineh, A., Shaaban, M. A., Akkasi, A., & Komeili, M. (2025). TactileNet: Bridging the Accessibility Gap with AI-Generated Tactile Graphics for Individuals with Vision Impairment. arXiv:2504.04722.
29. Faruqi, F., Perroni-Scharf, M., Walia, J., Zhu, Y., Feng, S., Degraen, D., & Mueller, S. (2025). TactStyle: Generating Tactile Textures with Generative AI for Digital Fabrication. *CHI 2025* / arXiv:2503.02007.
30. Generative AI for Tactile Accessibility: A Systematic Literature Review of Emerging Methods and Gaps (2025, preprint).
31. ASSETS 2025. A Comparative Evaluation of GenAI-Assisted Tactile Graphics from the Perspective of Totally Blind Professionals.
