"""把下载来的图片/掩膜整理成 EdgeConnect 能直接用的目录与 flist，并在开跑前做校验。

EdgeConnect 对目录有一条容易被忽略的硬约束：**测试模式下图片和掩膜按下标一一配对**
（dataset.py 的 load_mask 里 mask_type==6 用 self.mask_data[index]），
所以 TEST_FLIST 和 TEST_MASK_FLIST 的行数必须相等、顺序必须对应。
这个错误不会在训练时报，只会在出图时悄悄用错掩膜，20 小时后才发现。

用法：

    # 一步到位：切分 + 生成 flist + 校验
    python tools/prepare_dataset.py all \
        --images ./raw/celeba --masks ./raw/masks \
        --out ./datasets --name celeba

    # 分步
    python tools/prepare_dataset.py split --src ./raw/celeba --out ./datasets --name celeba
    python tools/prepare_dataset.py flist --out ./datasets --name celeba
    python tools/prepare_dataset.py check --out ./datasets --name celeba

目录约定（与 tools/run_experiments.sh 一致）：

    datasets/celeba_train/  celeba_val/  celeba_test/
    datasets/masks_train/   masks_val/   masks_test/
    datasets/celeba_train.flist ...
    datasets/masks_train.flist  ...
"""

import argparse
import os
import random
import shutil
import sys

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


# ---------------------------------------------------------------- 工具函数

def list_images(root):
    """递归收集目录下的图片，返回按路径排序的绝对路径列表。"""
    found = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                found.append(os.path.join(dirpath, fn))
    return sorted(found)


def read_flist(path):
    """读 flist，相对路径按 flist 自身所在目录解析（与 src/dataset.py 一致）。"""
    base = os.path.dirname(os.path.abspath(path))
    out = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            p = line.strip()
            if not p:
                continue
            if not os.path.isabs(p):
                cand = os.path.join(base, p)
                if os.path.exists(cand):
                    p = cand
            out.append(p)
    return out


def write_flist(paths, out):
    """写 flist。路径按 out 所在目录存成相对路径，整个目录搬到别的机器仍然有效。

    np.savetxt / np.genfromtxt 在含空格路径上不可靠，这里直接写纯文本。
    """
    base = os.path.dirname(os.path.abspath(out))
    rel = []
    for p in paths:
        rel.append(os.path.relpath(os.path.abspath(p), base))
    with open(out, 'w', encoding='utf-8') as f:
        f.write('\n'.join(rel) + '\n')


# ---------------------------------------------------------------- split

def cmd_split(args):
    files = list_images(args.src)
    if not files:
        sys.exit(f'在 {args.src} 下没有找到图片')

    rng = random.Random(args.seed)
    rng.shuffle(files)

    n_test = args.test
    n_val = args.val
    if n_test + n_val >= len(files):
        sys.exit(f'总图片 {len(files)} 张，不足以分配 val={n_val} + test={n_test}')

    parts = {
        'test': files[:n_test],
        'val': files[n_test:n_test + n_val],
        'train': files[n_test + n_val:],
    }

    print(f'{args.name}: 共 {len(files)} 张 -> train {len(parts["train"])} / '
          f'val {len(parts["val"])} / test {len(parts["test"])}')

    for split, paths in parts.items():
        dest = os.path.join(args.out, f'{args.name}_{split}')
        if os.path.exists(dest) and not args.force:
            sys.exit(f'{dest} 已存在。确认要覆盖请加 --force')
        if os.path.exists(dest):
            shutil.rmtree(dest)
        os.makedirs(dest)

        if args.link:
            for p in paths:
                # 用绝对路径建软链，避免相对链接随工作目录失效
                os.symlink(os.path.abspath(p), os.path.join(dest, os.path.basename(p)))
        else:
            for p in paths:
                shutil.copy2(p, os.path.join(dest, os.path.basename(p)))
        print(f'  {dest}  ({len(paths)} 张, {"软链" if args.link else "复制"})')


# ---------------------------------------------------------------- flist

def cmd_flist(args):
    for split in ('train', 'val', 'test'):
        d = os.path.join(args.out, f'{args.name}_{split}')
        if not os.path.isdir(d):
            sys.exit(f'缺少目录 {d}，先跑 split')
        files = list_images(d)
        out = os.path.join(args.out, f'{args.name}_{split}.flist')
        write_flist(files, out)
        print(f'{out}  ({len(files)} 行)')


# ---------------------------------------------------------------- check

def check_image(path):
    """返回 (ok, 说明)。只读头部信息，不整图解码。"""
    try:
        from PIL import Image
    except ImportError:
        return None, '未安装 Pillow，跳过解码检查'
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h = im.size
            mode = im.mode
        return True, f'{w}x{h} {mode}'
    except Exception as e:
        return False, str(e)


def cmd_check(args):
    problems = []
    warnings = []

    lists = {}
    for split in ('train', 'val', 'test'):
        for kind in (args.name, 'masks'):
            key = f'{kind}_{split}'
            p = os.path.join(args.out, key + '.flist')
            if not os.path.isfile(p):
                problems.append(f'缺少 flist: {p}')
                continue
            lists[key] = read_flist(p)
            if not lists[key]:
                problems.append(f'flist 为空: {p}')

    # 1) 测试集图片与掩膜按下标配对，行数必须相等。
    #    train/val 不要求相等：训练时每步从掩膜池里随机抽一张，图片数远多于掩膜数才是常态。
    a, b = lists.get(f'{args.name}_test'), lists.get('masks_test')
    if a and b:
        if len(a) != len(b):
            problems.append(
                f'test: 图片 {len(a)} 行 vs 掩膜 {len(b)} 行，数量必须一致。'
                f'测试模式下二者按下标配对，数量不等会错位')
        else:
            same = sum(os.path.basename(x) == os.path.basename(y) for x, y in zip(a, b))
            if same < len(a) * 0.9:
                warnings.append(
                    f'test: 只有 {same}/{len(a)} 组图片与掩膜同名。'
                    f'代码按下标配对不按文件名，数量相等即可，但请确认掩膜顺序确实是想要的')

    # 2) 路径存在性
    for key, paths in lists.items():
        missing = [p for p in paths if not os.path.isfile(p)]
        if missing:
            problems.append(f'{key}: {len(missing)}/{len(paths)} 个路径不存在，'
                            f'例如 {missing[0]}')

    # 3) 路径含空格。dataset.load_flist 已改为逐行读取，能正确处理；
    #    仍提示一下，因为用别的脚本（如 np.genfromtxt）读这些 flist 会出错
    for key, paths in lists.items():
        spaced = [p for p in paths if ' ' in p]
        if spaced:
            warnings.append(f'{key}: {len(spaced)} 个路径含空格，'
                            f'本仓库能读，但 np.genfromtxt 会截断，例如 {spaced[0]}')

    # 4) 抽样解码
    rng = random.Random(0)
    for key, paths in lists.items():
        exist = [p for p in paths if os.path.isfile(p)]
        if not exist:
            continue
        n = len(exist) if args.full else min(args.sample, len(exist))
        sample = exist if args.full else rng.sample(exist, n)
        bad = []
        for p in sample:
            ok, msg = check_image(p)
            if ok is False:
                bad.append((p, msg))
        if bad:
            problems.append(f'{key}: 抽样 {n} 张中 {len(bad)} 张无法解码，'
                            f'例如 {bad[0][0]}: {bad[0][1]}')

    # 5) 尺寸一致性。测试阶段 INPUT_SIZE=0，直接用原图尺寸，
    #    尺寸混杂会让 PSNR/SSIM 失去可比性（不同面积的图不好平均）。
    #    生成器内部已能把任意 H/W 补齐到 4 的倍数，非 4 倍数本身不再报错。
    for split in ('train', 'val', 'test'):
        key = f'{args.name}_{split}'
        exist = [p for p in lists.get(key, []) if os.path.isfile(p)]
        if not exist:
            continue
        n = len(exist) if args.full else min(args.sample, len(exist))
        sample = exist if args.full else rng.sample(exist, n)
        sizes = {}
        for p in sample:
            ok, msg = check_image(p)
            if ok:
                sizes[msg] = sizes.get(msg, 0) + 1
        if len(sizes) > 1:
            top = sorted(sizes.items(), key=lambda kv: -kv[1])[:3]
            detail = '、'.join(f'{k}({v}张)' for k, v in top)
            msg = (f'{key}: 抽样 {n} 张里有 {len(sizes)} 种尺寸，例如 {detail}')
            if split == 'test':
                problems.append(msg + '。测试集必须统一尺寸，否则 PSNR/SSIM 不可比')
            else:
                warnings.append(msg + '。训练时会缩放到 INPUT_SIZE，通常无碍')

    # 6) 掩膜是否为二值、是否全覆盖
    for split in ('train', 'val', 'test'):
        key = f'masks_{split}'
        paths = [p for p in lists.get(key, []) if os.path.isfile(p)]
        if not paths:
            continue
        sample = paths if len(paths) <= args.sample else rng.sample(paths, args.sample)
        nonbinary, full = [], []
        for p in sample:
            try:
                import numpy as np
                from PIL import Image
                with Image.open(p) as im:
                    a = np.array(im.convert('L'))
                u = np.unique(a)
                if not set(u.tolist()) <= {0, 1, 255}:
                    nonbinary.append((p, u[:5].tolist()))
                if (a > 0).mean() > 0.95:
                    full.append(p)
            except Exception:
                pass
        if nonbinary:
            warnings.append(f'{key}: {len(nonbinary)} 张掩膜不是二值，'
                            f'例如 {nonbinary[0][0]} 取值 {nonbinary[0][1]}。'
                            f'代码用 (mask>0) 二值化，通常无碍')
        if full:
            warnings.append(f'{key}: {len(full)} 张掩膜遮挡超过 95% 面积，'
                            f'这类样本没有可参考的内容，建议剔除')

    # 7) 掩膜数量是否够训练时随机采样
    train_masks = lists.get('masks_train', [])
    if train_masks and len(train_masks) < args.min_masks:
        warnings.append(f'masks_train 只有 {len(train_masks)} 张，'
                        f'训练时每步随机抽一张，建议至少 {args.min_masks} 张')

    # 汇总
    print('=' * 70)
    for key in sorted(lists):
        print(f'{key:<20} {len(lists[key]):>8} 条')
    print('=' * 70)

    for w in warnings:
        print(f'[警告] {w}')
    for p in problems:
        print(f'[错误] {p}')

    if problems:
        print(f'\n校验未通过：{len(problems)} 个错误，{len(warnings)} 个警告')
        return 1
    if warnings:
        print(f'\n校验通过（有 {len(warnings)} 个警告）')
    else:
        print('\n校验通过，可以开跑')
    return 0


# ---------------------------------------------------------------- all

def cmd_all(args):
    if not os.path.isdir(args.images):
        sys.exit(f'图片目录不存在: {args.images}')

    ns = argparse.Namespace(**vars(args))
    ns.src = args.images
    cmd_split(ns)
    cmd_flist(ns)

    if args.masks:
        if not os.path.isdir(args.masks):
            sys.exit(f'掩膜目录不存在: {args.masks}')
        ns.src = args.masks
        ns.name = 'masks'
        cmd_split(ns)
        cmd_flist(ns)
    else:
        print('\n未指定 --masks，跳过掩膜整理。'
              '注意 MASK=3（外部掩膜）必须要掩膜，否则训练配置会找不到文件。')
        return 0

    ns.name = args.name
    return cmd_check(ns)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p, need_src):
        if need_src:
            p.add_argument('--src', required=True, help='原始图片目录')
        p.add_argument('--out', default='./datasets', help='输出根目录')
        p.add_argument('--name', default='celeba', help='数据集名字，决定目录/文件名前缀')
        p.add_argument('--seed', type=int, default=10)
        p.add_argument('--val', type=int, default=2000, help='验证集张数')
        p.add_argument('--test', type=int, default=2000, help='测试集张数')
        p.add_argument('--link', action='store_true', help='建软链而不是复制')
        p.add_argument('--force', action='store_true', help='覆盖已存在目录')
        p.add_argument('--sample', type=int, default=200, help='check 时抽样的张数')
        p.add_argument('--full', action='store_true', help='check 时检查全部图片（慢）')
        p.add_argument('--min-masks', type=int, default=1000, dest='min_masks')

    p = sub.add_parser('split', help='把图片切成 train/val/test')
    common(p, True)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser('flist', help='为已有目录生成 flist')
    common(p, False)
    p.set_defaults(func=cmd_flist)

    p = sub.add_parser('check', help='开跑前校验')
    common(p, False)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser('all', help='split + flist + check 一次做完')
    common(p, False)
    p.add_argument('--images', required=True, help='原始图片目录')
    p.add_argument('--masks', default=None, help='原始掩膜目录')
    p.set_defaults(func=cmd_all)

    args = ap.parse_args()
    rc = args.func(args)
    sys.exit(rc or 0)


if __name__ == '__main__':
    main()