"""
WinCLIP 改进实验: 核燃料芯块领域专用 Prompt + 全局/局部异常分数拆分
=====================================================================
对比维度:
  1. Prompt:  通用(generic) vs 领域(domain, 芯块缺陷专用)
  2. 分数:    全局(global, 整图-文本) / 局部(local, 滑窗聚合) / 融合(fused)
  3. shot:    零样本(k=0) vs 少样本(k=5)

绕过 anomalib Engine, 直接调用 WinClipModel(torch), 用 CLIP 原生 transform(240),
自己拆分三种异常分数并用 sklearn 计算 image-AUROC / pixel-AUROC。

用法: python winclip_domain.py
"""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

import anomalib.models.image.winclip.torch_model as wt
from anomalib.models.image.winclip.torch_model import WinClipModel
from anomalib.models.image.winclip.utils import (
    class_scores,
    harmonic_aggregation,
    visual_association_score,
)

# ---------------- 路径 / 配置 ----------------
ROOT = Path(r"E:\Code\zhaoqingtao\zqtlab\anomalib\datasets\pellet3_gt100_enhance")
OUT = Path(r"E:\Code\XCY\results")
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CLASS_NAME = "nuclear fuel pellet"
K_SHOT = 5
SEED = 42
random.seed(SEED); torch.manual_seed(SEED)

# ============ 1. 领域专用 Prompt 集成 ============
# 针对核燃料芯块(陶瓷圆柱体)的正常状态与典型表面缺陷
PELLET_NORMAL = [
    "{}", "flawless {}", "intact {}", "perfect {}",
    "{} with smooth surface", "{} with intact surface",
    "{} without crack", "{} without chip", "{} without scratch",
]
PELLET_ANOMALOUS = [
    "damaged {}",
    "{} with crack", "{} with chip", "{} with broken edge",
    "{} with scratch", "{} with pit", "{} with hole",
    "{} with contamination", "{} with stain", "{} with surface defect",
]
PELLET_TEMPLATES = [
    "a photo of a {}.",
    "a close-up photo of a {}.",
    "a cropped photo of a {}.",
    "an industrial inspection photo of a {}.",
    "a grayscale photo of a {} for surface inspection.",
    "a photo of a {} for quality inspection.",
    "a photo of a {} for defect detection.",
    "a bright photo of a {}.",
    "a dark photo of a {}.",
    "a blurry photo of a {}.",
]


def domain_prompt_ensemble(class_name="object"):
    normal = [t.format(s.format(class_name)) for s in PELLET_NORMAL for t in PELLET_TEMPLATES]
    anomalous = [t.format(s.format(class_name)) for s in PELLET_ANOMALOUS for t in PELLET_TEMPLATES]
    return normal, anomalous


# ============ 2. 数据加载 (CLIP 原生 transform, 240) ============
def list_test():
    items = []
    for p in sorted((ROOT / "test" / "good").glob("*")):
        items.append((p, 0, None))
    for p in sorted((ROOT / "test" / "defect").glob("*")):
        m = ROOT / "ground_truth" / "defect" / f"{p.stem}_mask.png"
        items.append((p, 1, m if m.exists() else None))
    return items


def load_batch(paths, transform):
    return torch.stack([transform(Image.open(p).convert("RGB")) for p in paths])


def load_masks(mask_paths, size):
    out = []
    for m in mask_paths:
        if m is None:
            out.append(np.zeros(size, dtype=np.uint8))
        else:
            arr = np.array(Image.open(m).convert("L").resize(size[::-1], Image.NEAREST))
            out.append((arr > 0).astype(np.uint8))
    return np.stack(out)


# ============ 3. 全局 / 局部 / 融合 分数拆分 ============
@torch.no_grad()
def score_batch(model, batch):
    """返回 global(N,), local_map(N,gh,gw), fused_map(N,gh,gw)"""
    image_emb, window_embs, patch_emb = model.encode_image(batch)
    gh, gw = model.grid_size

    # --- 全局: 整图 embedding 与文本相似度 ---
    g = class_scores(image_emb, model.text_embeddings, model.temperature, target_class=1)

    # --- 局部(zero-shot): 仅多尺度滑窗, 调和聚合 ---
    win_maps = []
    for we, mask in zip(window_embs, model.masks):
        sc = class_scores(we, model.text_embeddings, model.temperature, target_class=1)
        win_maps.append(harmonic_aggregation(sc, model.grid_size, mask))
    local_zs = len(win_maps) / (1.0 / torch.stack(win_maps)).sum(dim=0)

    # --- 融合(zero-shot): 把全局当作"整图尺度"一起调和聚合 (anomalib 默认) ---
    fused_list = [g.view(-1, 1, 1).repeat(1, gh, gw)] + win_maps
    fused_zs = (len(win_maps) + 1) / (1.0 / torch.stack(fused_list)).sum(dim=0)

    # --- few-shot: 视觉关联分数, 与 zero-shot 平均 ---
    if model.k_shot:
        fs_list = [visual_association_score(patch_emb, model.patch_embeddings).reshape((-1, gh, gw))]
        for we, ref, mask in zip(window_embs, model.visual_embeddings, model.masks):
            sc = visual_association_score(we, ref)
            fs_list.append(harmonic_aggregation(sc, model.grid_size, mask))
        fs_map = torch.stack(fs_list).mean(dim=0)
        local_map = (local_zs + fs_map) / 2
        fused_map = (fused_zs + fs_map) / 2
        g = (g + fs_map.amax(dim=(-2, -1))) / 2
    else:
        local_map, fused_map = local_zs, fused_zs

    return g, local_map, fused_map


# ============ 4. 评估一个配置 ============
def evaluate(prompt_mode, kshot):
    # 切换 prompt
    wt.create_prompt_ensemble = domain_prompt_ensemble if prompt_mode == "domain" \
        else _GENERIC_ENSEMBLE

    model = WinClipModel(class_name=CLASS_NAME, scales=(2, 3), apply_transform=False).to(DEVICE).eval()
    transform = model._transform  # 原始CLIP预处理: PIL -> 归一化张量(240)

    # few-shot 参考图: 从 train/good 取 k 张
    if kshot:
        ref_paths = random.sample(sorted((ROOT / "train" / "good").glob("*")), kshot)
        ref = load_batch(ref_paths, transform).to(DEVICE)
        model.setup(reference_images=ref)

    items = list_test()
    gh = gw = None
    G, LMAX, FMAX, Y = [], [], [], []
    PX_LOCAL, PX_FUSED, PX_GT = [], [], []

    bs = 8
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        paths = [c[0] for c in chunk]
        labels = [c[1] for c in chunk]
        masks = [c[2] for c in chunk]
        batch = load_batch(paths, transform).to(DEVICE)
        g, local_map, fused_map = score_batch(model, batch)

        # 上采样到输入尺寸做像素评估
        size = batch.shape[-2:]
        lm = torch.nn.functional.interpolate(local_map.unsqueeze(1), size=size, mode="bilinear").squeeze(1)
        fm = torch.nn.functional.interpolate(fused_map.unsqueeze(1), size=size, mode="bilinear").squeeze(1)
        gt = load_masks(masks, (size[0], size[1]))

        G.append(g.cpu().numpy())
        LMAX.append(local_map.amax(dim=(-2, -1)).cpu().numpy())
        FMAX.append(fused_map.amax(dim=(-2, -1)).cpu().numpy())
        Y.extend(labels)
        PX_LOCAL.append(lm.cpu().numpy().reshape(len(chunk), -1))
        PX_FUSED.append(fm.cpu().numpy().reshape(len(chunk), -1))
        PX_GT.append(gt.reshape(len(chunk), -1))

    Y = np.array(Y)
    G = np.concatenate(G); LMAX = np.concatenate(LMAX); FMAX = np.concatenate(FMAX)
    px_local = np.concatenate(PX_LOCAL).ravel()
    px_fused = np.concatenate(PX_FUSED).ravel()
    px_gt = np.concatenate(PX_GT).ravel()

    res = {
        "prompt": prompt_mode, "k_shot": kshot,
        "img_AUROC_global": round(float(roc_auc_score(Y, G)), 4),
        "img_AUROC_local":  round(float(roc_auc_score(Y, LMAX)), 4),
        "img_AUROC_fused":  round(float(roc_auc_score(Y, FMAX)), 4),
        "pix_AUROC_local":  round(float(roc_auc_score(px_gt, px_local)), 4),
        "pix_AUROC_fused":  round(float(roc_auc_score(px_gt, px_fused)), 4),
    }
    return res


# 保存原始通用 prompt 函数引用
_GENERIC_ENSEMBLE = wt.create_prompt_ensemble


def main():
    configs = [
        ("generic", 0),
        ("domain", 0),
        ("domain", 5),
    ]
    rows = []
    for pm, k in configs:
        print(f"[run] prompt={pm} k_shot={k} ...")
        r = evaluate(pm, k)
        rows.append(r)
        print("   ", r)

    (OUT / "winclip_domain_ablation.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    # 打印表格
    hdr = ["prompt", "k", "img_glob", "img_loc", "img_fus", "pix_loc", "pix_fus"]
    print("\n" + "".join(f"{h:>10}" for h in hdr))
    print("-" * 70)
    for r in rows:
        print(f"{r['prompt']:>10}{r['k_shot']:>10}{r['img_AUROC_global']:>10}"
              f"{r['img_AUROC_local']:>10}{r['img_AUROC_fused']:>10}"
              f"{r['pix_AUROC_local']:>10}{r['pix_AUROC_fused']:>10}")
    print(f"\n[saved] {OUT / 'winclip_domain_ablation.json'}")


if __name__ == "__main__":
    main()
