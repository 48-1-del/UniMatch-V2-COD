# UniMatch-V2-COD：面向半监督伪装目标检测（硕士论文第 4 章实验工程）

本仓库基于 **UniMatch-V2 (TPAMI 2025)**（DINOv2 + DPT + 互补通道 Dropout + EMA Teacher）改造，专为 **半监督伪装目标检测（Semi-Supervised COD）** 设计，支持 2~4 卡分布式训练（`torchrun` DDP）、一键跑齐对照基线与消融实验，以及标准四项 COD 指标（$F_\beta^\omega, E_\phi, S_\alpha, M$）评测。

---

## 一、 第 4 章核心创新模块与代码对应关系（路线 B：去频域化语义融合 + 半监督不确定性一致性）

所有结构模块均实现于 [`model/util/cod_blocks.py`](model/util/cod_blocks.py) 并集成进 [`model/semseg/dpt.py`](model/semseg/dpt.py) 的 `DPTHead`，半监督一致性与损失函数位于 [`util/cod_semi_modules.py`](util/cod_semi_modules.py)，支持独立命令行开关直接对应毕业论文第 4 章消融表：

1. **4.2.1 模块一：各向异性条带-多尺度空洞上下文增强模块 (`ASDCModule`, `--no-asdc`)**
   - 借鉴通用场景解析 **Strip Pooling (CVPR 2020)** 与 **ASPP**，加在编码器投影后的深层语义特征 `layer_3_rn` / `layer_4_rn` 上；
   - 并行局部 1×1、空洞深度可分离卷积（$d=2,4$）与水平/垂直 1D 条带池化分支，采用零初始化残差投影，强化细长与局部遮挡伪装目标上下文聚合。
2. **4.2.2 模块二：语义门控多尺度注意力融合与动态点采样解码器 (`SGAFFFusionBlock` + `DySample2D`, `--no-sgaff` / `--no-dysample`)**
   - 彻底替换 `DPTHead` 原版 `FeatureFusionBlock`：内部残差单元升级为 **VAN-LKA (CVMJ 2023)** 大核分解注意力（`DW5×5 → DW5×5(d=3) → PW1×1`）；融合节点引入 **Attention U-Net (MIDL 2018)** 语义空间门控抑制浅层背景杂波，结合 **AFF / MS-CAM (WACV 2021)** 多尺度通道注意力实现尺度守恒加权融合；
   - 末端引入 **DySample (ICCV 2023)** 动态点采样上采样替换固定双线性插值输出头，精细恢复目标轮廓。
3. **4.2.3 模块三：互补双流不确定性像素互一致性 (`ComplementaryMutualConsistency`, `--no-mutual-consist`)**
   - 保持严格 `0.95` 伪标签阈值纯度，针对低于 `0.95` 被原版丢弃的模糊伪装区域，利用 `UniMatch-V2` 互补通道 Dropout 双流施加对称 JS 散度互一致性正则（零推理开销）。
4. **4.2.4 损失函数设计：`CODStructureLoss` (`--no-cod-loss`)**
   - 有标签分支采用边缘加权交叉熵与前景加权 Soft IoU（`wbce + 0.3 * wiou`），无标签分支配合纯正高置信度 CE 与不确定性互一致性联合训练。

---

## 二、 环境与预训练权重准备

### 1. 安装依赖（在你的多卡 GPU 工作站执行）
```bash
pip install -r requirements.txt
```

### 2. 下载 DINOv2 预训练权重
按照 UniMatch-V2 官方说明，将 DINOv2 预训练权重下载到 `./pretrained/` 目录：
- `pretrained/dinov2_small.pth`（推荐先跑通与做消融，24.8M 参数，速度快、显存友好）
- `pretrained/dinov2_base.pth`（用于最终主实验冲高分，86M 参数）

可从 UniMatch-V2 官方链接或 Facebook DINOv2 官方发布页下载：
- `https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth` -> 重命名为 `pretrained/dinov2_small.pth`
- `https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth` -> 重命名为 `pretrained/dinov2_base.pth`

---

## 三、 COD 数据集组织与切分（与第 3 章 SRFNet 严格一致）

数据目录采用 SINet-V2 / SRFNet / CamoTeacher 标准结构（4,040 张训练集 + 3 个公开测试集）：
```text
/path/to/COD_Dataset/
├── TrainDataset/
│   ├── Imgs/    # 4,040 张（CAMO-Train 1,000 + COD10K-Train 3,040）
│   └── GT/
└── TestDataset/
    ├── CAMO/    # 250 张（Imgs/, GT/）
    ├── COD10K/  # 2,026 张（Imgs/, GT/）
    └── NC4K/    # 4,121 张（Imgs/, GT/）
```

### 1. 修改配置文件中的数据路径
将 `configs/cod_dinov2_small.yaml` 和 `configs/cod_dinov2_base.yaml` 中的 `data_root` 改为你的实际路径。

### 2. 一键生成 1% / 5% / 10% / 20% / 30% 分层固定切分
```bash
python tools/prepare_cod_splits.py \
    --data-root /path/to/COD_Dataset \
    --out-dir splits/cod \
    --val-dataset CAMO \
    --seed 42
```

---

## 四、 多卡分布式训练（2~4 张 GPU）

### 1. 快速跑通 10% 标注对比实验（以 4 卡为例，2 卡只需把 `4` 改为 `2`）
```bash
# 下限：仅用 10% 有标签数据
bash scripts/train_cod.sh 4 29501 supervised 10p cod_dinov2_small

# 经典半监督基线：FixMatch (EMA Teacher)
bash scripts/train_cod.sh 4 29502 fixmatch 10p cod_dinov2_small

# 强基线：原版 UniMatch-V2 (TPAMI 2025)
bash scripts/train_cod.sh 4 29503 unimatch_v2 10p cod_dinov2_small

# 本文第 4 章完整方法：UniMatch-V2-COD (ASDC + Freq-LKA + DySample + CODStructureLoss)
bash scripts/train_cod.sh 4 29504 unimatch_v2_cod 10p cod_dinov2_small
```

### 2. 一键跑完第 4 章全套消融实验
```bash
bash scripts/run_ablations_cod.sh 4 10p cod_dinov2_small
```
也可切换为 `5p` / `20p` 或 `cod_dinov2_base` 配置文件。

---

## 五、 三基准完整评测（输出 Markdown 与 LaTeX 表格行）

训练完成后，使用 `eval_cod.py` 在 **CAMO、COD10K、NC4K** 上一键输出与第 3 章 SRFNet 表 1 相同顺序的 4 项指标（并可保存可视化掩膜图）：

```bash
python eval_cod.py \
    --config configs/cod_dinov2_small.yaml \
    --checkpoint exp/cod/unimatch_v2_cod/cod_dinov2_small/10p/best_ema.pth \
    --use-ema \
    --datasets CAMO COD10K NC4K \
    --save-preds vis_preds/10p
```
