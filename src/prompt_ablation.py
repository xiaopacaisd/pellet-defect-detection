"""
Task3: 领域 Prompt 词条消融 (留一法, zero-shot)
逐组移除一类缺陷描述词, 看 image-AUROC(全局) 与 pixel-AUROC(融合) 的下降,
证明每类领域缺陷词都对性能有贡献。
"""
import json
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

import anomalib.models.image.winclip.torch_model as wt
from anomalib.models.image.winclip.torch_model import WinClipModel

from winclip_domain import (
    ROOT, OUT, DEVICE, CLASS_NAME,
    PELLET_NORMAL, PELLET_TEMPLATES,
    score_batch, list_test, load_masks,
)

# 缺陷词分组(留一法逐组移除)
DEFECT_GROUPS = {
    "裂纹crack": ["{} with crack"],
    "缺角chip": ["{} with chip", "{} with broken edge"],
    "划痕scratch": ["{} with scratch"],
    "凹坑pit": ["{} with pit", "{} with hole"],
    "污染contam": ["{} with contamination", "{} with stain"],
    "泛化damage": ["damaged {}", "{} with surface defect"],
}
ALL_ANOMALOUS = [s for g in DEFECT_GROUPS.values() for s in g]


def make_ensemble(anomalous_states):
    def fn(class_name="object"):
        normal = [t.format(s.format(class_name)) for s in PELLET_NORMAL for t in PELLET_TEMPLATES]
        anomalous = [t.format(s.format(class_name)) for s in anomalous_states for t in PELLET_TEMPLATES]
        return normal, anomalous
    return fn


@torch.no_grad()
def evaluate(anomalous_states):
    wt.create_prompt_ensemble = make_ensemble(anomalous_states)
    model = WinClipModel(class_name=CLASS_NAME, scales=(2, 3), apply_transform=False).to(DEVICE).eval()
    transform = model._transform
    items = list_test()
    Y, G, PX_F, PX_GT = [], [], [], []
    bs = 8
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        batch = torch.stack([transform(Image.open(c[0]).convert("RGB")) for c in chunk]).to(DEVICE)
        g, _, fused = score_batch(model, batch)
        size = batch.shape[-2:]
        fm = torch.nn.functional.interpolate(fused.unsqueeze(1), size=size, mode="bilinear").squeeze(1)
        gt = load_masks([c[2] for c in chunk], (size[0], size[1]))
        Y.extend([c[1] for c in chunk])
        G.append(g.cpu().numpy())
        PX_F.append(fm.cpu().numpy().reshape(len(chunk), -1))
        PX_GT.append(gt.reshape(len(chunk), -1))
    Y = np.array(Y)
    img = roc_auc_score(Y, np.concatenate(G))
    pix = roc_auc_score(np.concatenate(PX_GT).ravel(), np.concatenate(PX_F).ravel())
    return round(float(img), 4), round(float(pix), 4)


def main():
    rows = []
    base_img, base_pix = evaluate(ALL_ANOMALOUS)
    rows.append({"config": "全部缺陷词(基线)", "img_AUROC": base_img, "pix_AUROC": base_pix,
                 "d_img": 0.0, "d_pix": 0.0})
    print(f"全部缺陷词(基线): img={base_img} pix={base_pix}")

    for name, group in DEFECT_GROUPS.items():
        remain = [s for s in ALL_ANOMALOUS if s not in group]
        img, pix = evaluate(remain)
        rows.append({"config": f"去除[{name}]", "img_AUROC": img, "pix_AUROC": pix,
                     "d_img": round(img - base_img, 4), "d_pix": round(pix - base_pix, 4)})
        print(f"去除[{name}]: img={img}({img-base_img:+.4f}) pix={pix}({pix-base_pix:+.4f})")

    (OUT / "prompt_ablation.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[saved] {OUT / 'prompt_ablation.json'}")


if __name__ == "__main__":
    main()
