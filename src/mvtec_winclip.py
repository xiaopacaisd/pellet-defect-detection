"""
Task1: WinCLIP 在公开基准 MVTec-AD 上的泛化验证
对多个类别跑 zero-shot / few-shot(k=5), 报告 image/pixel AUROC(融合分数),
与已发表 WinCLIP 论文及 PatchCore baseline 对标, 证明方法泛化性。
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

from winclip_domain import score_batch, _GENERIC_ENSEMBLE

MVTEC = Path(r"E:\Code\zhaoqingtao\zqtlab\anomalib\datasets\MVTec")
OUT = Path(r"E:\Code\XCY\results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CATEGORIES = ["bottle", "hazelnut", "capsule", "grid", "wood", "metal_nut"]
K_SHOT = 5
random.seed(42); torch.manual_seed(42)


def list_mvtec_test(cat_root):
    items = []
    for sub in sorted((cat_root / "test").iterdir()):
        if not sub.is_dir():
            continue
        if sub.name == "good":
            for p in sorted(sub.glob("*.png")):
                items.append((p, 0, None))
        else:
            for p in sorted(sub.glob("*.png")):
                m = cat_root / "ground_truth" / sub.name / f"{p.stem}_mask.png"
                items.append((p, 1, m if m.exists() else None))
    return items


def load_masks(mask_paths, size):
    out = []
    for m in mask_paths:
        if m is None:
            out.append(np.zeros(size, dtype=np.uint8))
        else:
            arr = np.array(Image.open(m).convert("L").resize(size[::-1], Image.NEAREST))
            out.append((arr > 0).astype(np.uint8))
    return np.stack(out)


@torch.no_grad()
def eval_category(cat, kshot):
    wt.create_prompt_ensemble = _GENERIC_ENSEMBLE  # MVTec 用通用prompt, 类名=类别
    cat_root = MVTEC / cat
    class_name = cat.replace("_", " ")
    model = WinClipModel(class_name=class_name, scales=(2, 3), apply_transform=False).to(DEVICE).eval()
    transform = model._transform

    if kshot:
        ref_paths = random.sample(sorted((cat_root / "train" / "good").glob("*.png")), kshot)
        ref = torch.stack([transform(Image.open(p).convert("RGB")) for p in ref_paths]).to(DEVICE)
        model.setup(reference_images=ref)

    items = list_mvtec_test(cat_root)
    Y, FMAX, PX_F, PX_GT = [], [], [], []
    bs = 8
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        batch = torch.stack([transform(Image.open(c[0]).convert("RGB")) for c in chunk]).to(DEVICE)
        _, _, fused = score_batch(model, batch)
        size = batch.shape[-2:]
        fm = torch.nn.functional.interpolate(fused.unsqueeze(1), size=size, mode="bilinear").squeeze(1)
        gt = load_masks([c[2] for c in chunk], (size[0], size[1]))
        Y.extend([c[1] for c in chunk])
        FMAX.append(fused.amax(dim=(-2, -1)).cpu().numpy())
        PX_F.append(fm.cpu().numpy().reshape(len(chunk), -1))
        PX_GT.append(gt.reshape(len(chunk), -1))
    Y = np.array(Y)
    img = roc_auc_score(Y, np.concatenate(FMAX))
    pix = roc_auc_score(np.concatenate(PX_GT).ravel(), np.concatenate(PX_F).ravel())
    return round(float(img), 4), round(float(pix), 4)


def main():
    rows = []
    for cat in CATEGORIES:
        z_img, z_pix = eval_category(cat, 0)
        f_img, f_pix = eval_category(cat, K_SHOT)
        r = {"category": cat, "zs_img": z_img, "zs_pix": z_pix, "fs_img": f_img, "fs_pix": f_pix}
        rows.append(r)
        print(f"{cat:>10}  zeroshot img/pix={z_img}/{z_pix}   fewshot(k5) img/pix={f_img}/{f_pix}")

    avg = {k: round(float(np.mean([r[k] for r in rows])), 4)
           for k in ["zs_img", "zs_pix", "fs_img", "fs_pix"]}
    rows.append({"category": "AVERAGE", **avg})
    print(f"\n  AVERAGE  zeroshot img/pix={avg['zs_img']}/{avg['zs_pix']}   "
          f"fewshot(k5) img/pix={avg['fs_img']}/{avg['fs_pix']}")
    print("\n[参考] WinCLIP原论文 MVTec均值: zero-shot image~91.8 pixel~85.1; "
          "WinCLIP+ few-shot(k=4) image~95 pixel~96")
    (OUT / "mvtec_winclip.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {OUT / 'mvtec_winclip.json'}")


if __name__ == "__main__":
    main()
