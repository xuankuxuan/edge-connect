#!/usr/bin/env bash
# AutoDL 环境准备。在实例的 /root/autodl-tmp/edge-connect 目录下执行：
#   bash tools/setup_autodl.sh
#
# 不要用仓库自带的 requirements.txt：那套版本固定在 PyTorch 1.1 时代，
# 与 AutoDL 镜像自带的 torch 2.x 冲突。代码其余部分已适配到 numpy 2.x，
# 因此这里不再把 numpy 钉回旧版本。

set -euo pipefail

echo "==> Python: $(python -V)"
echo "==> 已有 torch: $(python -c 'import torch; print(torch.__version__, torch.cuda.is_available())' 2>/dev/null || echo '未安装')"

if ! python -c "import torch" 2>/dev/null; then
    echo "==> 安装 PyTorch 2.1.0 (CUDA 11.8)"
    pip install -q torch==2.1.0 torchvision==0.16.0 \
        --index-url https://download.pytorch.org/whl/cu118
fi

echo "==> 安装其余依赖"
pip install -q \
    numpy scipy matplotlib pillow \
    opencv-python-headless \
    scikit-image imageio pyyaml tqdm thop

echo "==> 版本确认"
python - <<'PY'
import torch, torchvision, numpy, cv2, skimage, imageio, scipy, yaml
print(f"torch        {torch.__version__}  cuda={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU          {torch.cuda.get_device_name(0)}")
print(f"torchvision  {torchvision.__version__}")
print(f"numpy        {numpy.__version__}")
print(f"scipy        {scipy.__version__}")
print(f"opencv       {cv2.__version__}")
print(f"scikit-image {skimage.__version__}")
print(f"imageio      {imageio.__version__}")
PY

echo "==> 冒烟测试：两个生成器前向 + 反向"
python - <<'PY'
import sys, torch
sys.path.insert(0, '.')
from src.networks import EdgeGenerator, InpaintGenerator

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
for use in (False, True):
    eg = EdgeGenerator(use_scconv=use).to(dev).train()
    ig = InpaintGenerator(use_scconv=use).to(dev).train()
    m = torch.zeros(1, 1, 256, 256, device=dev)
    m[:, :, 60:200, 60:200] = 1.0
    e = eg(torch.rand(1, 3, 256, 256, device=dev), m)
    i = ig(torch.rand(1, 5 if use else 4, 256, 256, device=dev), m)
    (e.mean() + i.mean()).backward()
    print(f"use_scconv={use}  edge {tuple(e.shape)}  inpaint {tuple(i.shape)}  反向 OK")
print("OK")
PY

echo
echo "==> 下一步："
echo "    python tools/profile_models.py --size 256      # 参数量/计算量"
echo "    bash tools/run_experiments.sh --dry-run        # 查看训练顺序与耗时估算"