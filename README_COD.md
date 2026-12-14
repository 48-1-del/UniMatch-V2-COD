# UniMatch-V2-COD：面向半监督伪装目标检测（硕士论文第 4 章实验工程）

本仓库基于 **UniMatch-V2 (TPAMI 2025)**（DINOv2 + DPT + 互补通道 Dropout + EMA Teacher）改造，专为 **半监督伪装目标检测（Semi-Supervised COD）** 设计，支持 2~4 卡分布式训练（`torchrun` DDP）、一键跑齐对照基线与消融实验，以及标准四项 COD 指标（$F_\beta^\omega, E_\phi, S_\alpha, M$）评测。

---

## 一、 第 4 章核心创新模块与代码对应关系

所有模块均实现于 [`util/cod_semi_modules.py`](util/cod_semi_modules.py) 与 [`model/semseg/dpt.py`](model/semseg/dpt.py)，并可在 YAML 或 CLI 中独立开关，直接对应毕业论文第 4 章消融实验表：

1. **有监督边界加权结构损失 (`CODStructureLoss`)**
   - 仅用于有标签 GT 分支（避免在无标签 CutMix 拼接缝上放大伪标签噪声），结合局部边界加权 BCE 与前景加权 Soft IoU。
2. **模块一：前背景解耦动态置信度阈值 (`DecoupledDynamicThreshold`，借鉴 FreeMatch)**
   - 针对伪装目标前景置信度天然低于背景的问题，跨卡同步 EMA 追踪前景与背景置信度均值 $\tau_{fg}, \tau_{bg}$，对背景保持严格过滤（默认 `[0.92, 0.98]`）抑制假阳性，对前景采用自适应较低阈值（默认 `[0.65, 0.88]`）避免伪装目标被大面积滤除。
3. **模块二：无损双旋转一致性伪标签净化 (`RotationConsistencyPurifier`，借鉴 CamoTeacher)**
   - 在 EMA Teacher 端对无标签弱视图施加无损 90°/180°/270° 旋转（`torch.rot90`，无黑边、无插值模糊），输出：
     - 双视角融合去噪伪标签；
     - 像素级一致性权重 $W_{pix}$；
     - 实例级可靠性权重 $W_{inst}$。
4. **模块三：干净 GT 原型记忆库驱动的模糊边界对比正则 (`CleanPrototypeContrastiveLoss`，借鉴 U2PL / PixCon)**
   - 仅使用**有标签 GT 中分类正确的像素**更新前景/背景 EMA 原型（零伪标签污染）；
   - 在解码器高分辨率特征层（训练专用轻量投影头，**推理时零额外计算开销**）对无标签图像中的中低置信度模糊边界像素施加软原型对齐损失。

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
