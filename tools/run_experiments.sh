#!/usr/bin/env bash
# 一组完整的 EdgeConnect 训练 + 推理。
#
#   bash tools/run_experiments.sh <实验名> <use_scconv 0|1> [数据集名]
#
# 例：
#   bash tools/run_experiments.sh baseline 0 celeba
#   bash tools/run_experiments.sh scconv   1 celeba
#
# 产物都在 ./checkpoints/<实验名>/ 下：
#   EdgeModel_gen.pth / InpaintingModel_gen.pth   权重
#   results/                                      测试集修复结果（算 PSNR/SSIM/FID 用）
#   samples/                                      训练中每 SAMPLE_INTERVAL 次的对比图
#
# 数据集目录约定（都放在 ./datasets/ 下，用 scripts/flist.py 生成三个 .flist）：
#   datasets/<数据集名的前缀>_train.flist / _val.flist / _test.flist
#   datasets/masks_train.flist / masks_val.flist / masks_test.flist

set -euo pipefail

NAME=${1:?用法: bash tools/run_experiments.sh <实验名> <use_scconv 0|1> [数据集名]}
USE_SC=${2:?用法: bash tools/run_experiments.sh <实验名> <use_scconv 0|1> [数据集名]}
DATASET=${3:-celeba}

CKPT=./checkpoints/$NAME
mkdir -p "$CKPT"

echo "==> 实验: $NAME   use_scconv=$USE_SC   数据集: $DATASET"
python - <<PY
import os
from src.config import DEFAULT_CONFIG
import yaml

cfg = dict(DEFAULT_CONFIG)
cfg.pop('PATH', None)
cfg.update(
    MODE=1,
    MODEL=1,
    MASK=3,
    EDGE=1,
    NMS=1,
    INPUT_SIZE=256,
    USE_SCCONV=bool($USE_SC),
    TRAIN_FLIST='./datasets/${DATASET}_train.flist',
    VAL_FLIST='./datasets/${DATASET}_val.flist',
    TEST_FLIST='./datasets/${DATASET}_test.flist',
    TRAIN_EDGE_FLIST='',
    VAL_EDGE_FLIST='',
    TEST_EDGE_FLIST='',
    TRAIN_MASK_FLIST='./datasets/masks_train.flist',
    VAL_MASK_FLIST='./datasets/masks_val.flist',
    TEST_MASK_FLIST='./datasets/masks_test.flist',
    SAVE_INTERVAL=50000,
    SAMPLE_INTERVAL=5000,
    LOG_INTERVAL=100,
)
with open(os.path.join('$CKPT', 'config.yml'), 'w') as f:
    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=True)
print('写入配置:', os.path.join('$CKPT', 'config.yml'))
PY

echo
echo "==> 第 1 阶段：训练边缘生成器"
python main.py --path "$CKPT" --model 1 --use_scconv "$USE_SC"

echo
echo "==> 第 2 阶段：训练修复网络（用真实边缘）"
python main.py --path "$CKPT" --model 2 --use_scconv "$USE_SC"

echo
echo "==> 第 3 阶段：测试集出图"
python test.py --path "$CKPT" --model 3 \
  --input ./datasets/${DATASET}_test_images \
  --mask  ./datasets/masks_test_images \
  --output "$CKPT/results"

echo
echo "==> 完成。结果在 $CKPT/results"
echo "    下一步算指标："
echo "      python scripts/metrics.py --data-path ./datasets/${DATASET}_test_images --output-path $CKPT/results"
echo "      python scripts/fid_score.py --path ./datasets/${DATASET}_test_images $CKPT/results --gpu 0"