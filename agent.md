# 本仓库当前任务（2026-12 起）

## 背景
用户（李乐轩，西安工业大学硕士，导师赵莉教授）撰写硕士论文《基于生成对抗网络的结构引导式图像修复算法研究》。论文结构模拟师兄梁欢论文的组织方式。**中期消融实验数据是假的，绝不能沿用，全部要在 AutoDL 上重新训练取真实值。**

## 论文结构（已定稿，见「论文/详细内容/论文结构与结果框架.md」）
- 第3章 算法一：基于 SCConv 低冗余生成器的结构引导式图像修复（骨干 = EdgeConnect + SCConv，B 半替换）
- 第4章 算法二：算法一骨干 + SFE/ZeroRA 多尺度融合 + FFL 焦点频率损失（最终方法）
- 第5章 展望：MSDRP、AFW 只写文字，不做算法、不训练
- 消融按 A/B/C/D 逐模块（A基线 / B+SCConv / C+多尺度融合 / D完整）

## 代码任务（本仓库，三个模块全部写成代码）
- [x] SCConv（`src/modules/scconv.py`，`use_scconv` 开关，B2 半替换）
- [x] SFE 轻量化结构特征编码器 + ZeroRA 零初始化残差加法（`src/networks.py`，`use_sfe` 开关，嵌入 InpaintGenerator 三个编码器阶段）
- [x] FFL 焦点频率损失（`src/loss.py:FocalFrequencyLoss`，`use_ffl` 开关，接入 InpaintingModel）
- [x] 训练/测试脚本支持各分支开/关，供 AutoDL 跑 A/B/C/D

## 开关 ↔ 消融对应（A/B/C/D）
| 分支 | use_scconv | use_sfe | use_ffl | 含义 |
|---|---|---|---|---|
| A | 0 | 0 | 0 | 基线（原版 EdgeConnect） |
| B | 1 | 0 | 0 | +SCConv（第3章算法一） |
| C | 1 | 1 | 0 | +SCConv+SFE/ZeroRA |
| D | 1 | 1 | 1 | 完整方法（第4章算法二） |

AutoDL 上按序跑（同一个数据集、同一配置，结果才能做消融对比）：
```bash
bash tools/run_experiments.sh A_base 0 0 0 celeba
bash tools/run_experiments.sh B_scconv 1 0 0 celeba
bash tools/run_experiments.sh C_sfe 1 1 0 celeba
bash tools/run_experiments.sh D_ffl 1 1 1 celeba
```
冒烟/参数检查：
```bash
python tools/smoke_test.py        # 四分支前向/反向/参数量，秒级
python tools/profile_models.py    # Params/FLOPs 表（论文表1 数据源）
```

## 约束
- 实测参数：Baseline 21.536M/122.64G；SCConv 14.012M/91.98G（−34.9%/−25.0%）；+SFE 14.076M/92.46G（SFE 仅 +0.064M/+0.48G，轻量）。FFL 是损失函数不占参数量
- 形状：两生成器需 H,W 可被 4 整除，`_pad_to_multiple` 已处理非 4 倍数输入
- 测试模式 INPUT_SIZE=0（原图尺寸），训练 INPUT_SIZE=256
- 训练配置等见 `tools/run_experiments.sh`、`tools/prepare_dataset.py`