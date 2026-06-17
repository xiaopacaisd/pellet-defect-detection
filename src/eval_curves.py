"""
Task2: ROC 曲线对比 + 最佳模型混淆矩阵 (pellet 数据集, 图像级)
方法: PatchCore(迁移学习) / WinCLIP通用-零样本 / WinCLIP领域-5样本
"""
import random
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, confusion_matrix

import anomalib.models.image.winclip.torch_model as wt
from anomalib.models.image.winclip.torch_model import WinClipModel
from winclip_domain import (ROOT, OUT, DEVICE, CLASS_NAME, domain_prompt_ensemble,
                            score_batch, list_test, _GENERIC_ENSEMBLE)
import run_experiment as R  # 触发 anomalib Windows 补丁(symlink/rich)
from anomalib.engine import Engine

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
random.seed(42); torch.manual_seed(42)


@torch.no_grad()
def winclip_scores(prompt_mode, kshot):
    wt.create_prompt_ensemble = domain_prompt_ensemble if prompt_mode == "domain" else _GENERIC_ENSEMBLE
    model = WinClipModel(class_name=CLASS_NAME, scales=(2, 3), apply_transform=False).to(DEVICE).eval()
    transform = model._transform
    if kshot:
        refs = random.sample(sorted((ROOT / "train" / "good").glob("*")), kshot)
        ref = torch.stack([transform(Image.open(p).convert("RGB")) for p in refs]).to(DEVICE)
        model.setup(reference_images=ref)
    items = list_test()
    Y, S = [], []
    bs = 8
    for i in range(0, len(items), bs):
        chunk = items[i:i + bs]
        batch = torch.stack([transform(Image.open(c[0]).convert("RGB")) for c in chunk]).to(DEVICE)
        _, _, fused = score_batch(model, batch)
        Y.extend([c[1] for c in chunk])
        S.append(fused.amax(dim=(-2, -1)).cpu().numpy())
    return np.array(Y), np.concatenate(S)


def patchcore_scores():
    dm = R.build_datamodule((256, 256))
    model = R.build_model("patchcore", 0)
    engine = Engine(default_root_dir=str(OUT / "patchcore_curve"), accelerator="gpu", devices=1)
    engine.fit(model=model, datamodule=dm)
    preds = engine.predict(model=model, datamodule=dm)
    Y, S = [], []
    for b in preds:
        Y.append(b["label"].cpu().numpy())
        S.append(b["pred_scores"].cpu().numpy())
    return np.concatenate(Y), np.concatenate(S)


def main():
    methods = {}
    print("[1/3] PatchCore ..."); methods["PatchCore(迁移学习)"] = patchcore_scores()
    print("[2/3] WinCLIP 通用-零样本 ..."); methods["WinCLIP 通用-零样本"] = winclip_scores("generic", 0)
    print("[3/3] WinCLIP 领域-5样本 ..."); methods["WinCLIP 领域-5样本"] = winclip_scores("domain", 5)

    # ROC 曲线
    plt.figure(figsize=(6.5, 6))
    for name, (y, s) in methods.items():
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    plt.xlabel("假正率 FPR"); plt.ylabel("真正率 TPR")
    plt.title("核燃料芯块缺陷检测 ROC 曲线对比 (图像级)")
    plt.legend(loc="lower right"); plt.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(OUT / "roc_compare.png", dpi=150)
    print(f"[saved] {OUT / 'roc_compare.png'}")

    # 最佳模型混淆矩阵 (WinCLIP 领域-5样本, F1最优阈值)
    y, s = methods["WinCLIP 领域-5样本"]
    prec, rec, thr = precision_recall_curve(y, s)
    f1 = 2 * prec * rec / (prec + rec + 1e-8)
    best_thr = thr[np.argmax(f1[:-1])]
    pred = (s >= best_thr).astype(int)
    cm = confusion_matrix(y, pred)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=14)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["正常", "缺陷"]); ax.set_yticklabels(["正常", "缺陷"])
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    ax.set_title(f"混淆矩阵: WinCLIP 领域-5样本\n(F1最优阈值={best_thr:.3f})")
    fig.colorbar(im, fraction=0.046)
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150)
    print(f"[saved] {OUT / 'confusion_matrix.png'}")
    print(f"混淆矩阵 TN={cm[0,0]} FP={cm[0,1]} FN={cm[1,0]} TP={cm[1,1]}")


if __name__ == "__main__":
    main()
