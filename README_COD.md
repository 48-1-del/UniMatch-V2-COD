# UniMatch-V2-COD：面向半监督伪装目标检测（硕士论文第 4 章实验工程）

本仓库基于 **UniMatch-V2 (TPAMI 2025)**（DINOv2 + DPT + 互补通道 Dropout + EMA Teacher）改造，专为 **半监督伪装目标检测（Semi-Supervised COD）** 设计，支持 2~4 卡分布式训练（`torchrun` DDP）、一键跑齐对照基线与消融实验，以及标准四项 COD 指标（$F_\beta^\omega, E_\phi, S_\alpha, M$）评测。

---

## 一、 第 4 章核心创新模块与代码对应关系

所有模块均实现于 [`util/cod_semi_modules.py`](util/cod_semi_modules.py) 与 [`train_cod.py`](train_cod.py)，并可在 YAML 或 CLI 中独立开关，直接对应毕业论文第 4 章消融实验表（推理阶段零额外参数开销）：

1. **模块一：伪装结构与边缘感知的双分支监督 (`CODStructureLoss` + 无标签 Pre-CutMix 边缘加权与守卫 Soft Dice)**
   - 有标签分支采用均衡边界加权 BCE + 前景加权 Soft IoU；
   - 无标签分支在 CutMix 拼接前提取教师边界权重图（避免人工拼接缝干扰），配合按图守卫的前景 Soft Dice 损失，拉齐有/无标签梯度量级，防止极低标注比例下的过拟合。
2. **模块二：分布内对称双视角伪标签净化与一致性门控 (`FlipEquivariantPurifier` + `AgreementThresholding`)**
   - 在 EMA Teacher 端采用无损水平翻转构建分布内对称双视角集成（零插值模糊、保留正向语义先验），输出像素级一致性权重；
   - 保持背景严格 `0.95` 过滤阈值以杜绝假阳性，仅当原始与翻转视图共同高一致预测前景（$\ge 0.90$ 且差异 $\le 0.10$）时召回隐蔽前景像素。
3. **模块三：互补通道不确定性区域互一致性正则 (`ComplementaryMutualConsistency`)**
   - 利用 UniMatch-V2 互补通道 Dropout 双流（掩膜 $M$ 与 $1-M$），在非 CutMix 重叠的不确定边缘像素上施加对称 JS 散度互一致性约束，既避免确认偏误又保持零推理额外开销。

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

# 本文第 4 章完整方法：UniMatch-V2-COD (M1 + M2 + M3)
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
