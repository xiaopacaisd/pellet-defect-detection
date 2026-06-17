"""
定性可视化: 通用 Prompt vs 领域 Prompt 的局部异常热力图对比 (zero-shot)
为每个缺陷样本绘制: 原图 | 真值掩码 | 通用prompt融合热力图 | 领域prompt融合热力图
直观证明领域 prompt 对缺陷定位的提升。
"""
import random
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import anomalib.models.image.winclip.torch_model as wt
from anomalib.models.image.winclip.torch_model import WinClipModel

from winclip_domain import (
    ROOT, OUT, DEVICE, CLASS_NAME,
    domain_prompt_ensemble, score_batch, load_masks,
    _GENERIC_ENSEMBLE,
)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
random.seed(0)


def build_model(prompt_mode):
    wt.create_prompt_ensemble = domain_prompt_ensemble if prompt_mode == "domain" else _GENERIC_ENSEMBLE
    m = WinClipModel(class_name=CLASS_NAME, scales=(2, 3), apply_transform=False).to(DEVICE).eval()
    return m


def fused_map_for(model, pil_imgs):
    transform = model._transform
    batch = torch.stack([transform(im) for im in pil_imgs]).to(DEVICE)
    _, _, fused = score_batch(model, batch)
    size = batch.shape[-2:]
    fm = torch.nn.functional.interpolate(fused.unsqueeze(1), size=size, mode="bilinear").squeeze(1)
    return fm.cpu().numpy(), size


def main():
    # 选 4 张缺陷样本
    defects = sorted((ROOT / "test" / "defect").glob("*"))
    picks = random.sample(defects, 4)
    pil_imgs = [Image.open(p).convert("RGB") for p in picks]
    mask_paths = [ROOT / "ground_truth" / "defect" / f"{p.stem}_mask.png" for p in picks]

    m_gen = build_model("generic")
    m_dom = build_model("domain")
    fm_gen, size = fused_map_for(m_gen, pil_imgs)
    fm_dom, _ = fused_map_for(m_dom, pil_imgs)
    gts = load_masks(mask_paths, (size[0], size[1]))

    # 逐图百分位归一化(各自[1%,99%]->[0,1]), 比较热力"集中位置"而非绝对幅值
    def norm(m):
        lo, hi = np.percentile(m, 1), np.percentile(m, 99)
        return np.clip((m - lo) / (hi - lo + 1e-8), 0, 1)
    fm_gen = np.stack([norm(x) for x in fm_gen])
    fm_dom = np.stack([norm(x) for x in fm_dom])
    vmin, vmax = 0.0, 1.0

    n = len(picks)
    fig, axes = plt.subplots(n, 4, figsize=(12, 3 * n))
    col_titles = ["原图", "真值掩码", "通用Prompt 热力图", "领域Prompt 热力图"]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=12)

    for i, (p, im) in enumerate(zip(picks, pil_imgs)):
        disp = im.resize((size[1], size[0]))
        axes[i, 0].imshow(disp); axes[i, 0].set_ylabel(p.stem, fontsize=9)
        axes[i, 1].imshow(gts[i], cmap="gray")
        axes[i, 2].imshow(disp); axes[i, 2].imshow(fm_gen[i], cmap="jet", alpha=0.5, vmin=vmin, vmax=vmax)
        axes[i, 3].imshow(disp); axes[i, 3].imshow(fm_dom[i], cmap="jet", alpha=0.5, vmin=vmin, vmax=vmax)
        for j in range(4):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])

    fig.suptitle("WinCLIP 零样本: 通用 vs 领域 Prompt 局部异常定位对比", fontsize=14)
    plt.tight_layout()
    out = OUT / "winclip_heatmap_compare.png"
    plt.savefig(out, dpi=150)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
