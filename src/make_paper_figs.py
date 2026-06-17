"""生成论文所需补充图: MVTec泛化 / prompt消融 / 领域prompt增益 / 系统输出演示"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False
R = Path(r"E:\Code\XCY\results")


def fig_mvtec():
    data = json.loads((R / "mvtec_winclip.json").read_text(encoding="utf-8"))
    rows = [d for d in data if d["category"] != "AVERAGE"]
    cats = [d["category"] for d in rows]
    x = np.arange(len(cats)); w = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, key1, key2, title in [
        (axes[0], "zs_img", "fs_img", "图像级 AUROC"),
        (axes[1], "zs_pix", "fs_pix", "像素级 AUROC")]:
        ax.bar(x - w/2, [d[key1] for d in rows], w*2*0.45, label="零样本", color="#90A4AE")
        ax.bar(x + w/2, [d[key2] for d in rows], w*2*0.45, label="5样本", color="#1565C0")
        ax.set_xticks(x); ax.set_xticklabels(cats, rotation=20); ax.set_ylim(0.4, 1.0)
        ax.set_title(title); ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("WinCLIP 在公开基准 MVTec-AD 上的泛化验证 (6类)", fontsize=14)
    plt.tight_layout(); plt.savefig(R / "mvtec_bar.png", dpi=150); print("mvtec_bar.png")


def fig_prompt_ablation():
    data = json.loads((R / "prompt_ablation.json").read_text(encoding="utf-8"))
    rows = [d for d in data if d["config"].startswith("去除")]
    names = [d["config"].replace("去除[", "").replace("]", "") for d in rows]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(y - 0.2, [d["d_img"] for d in rows], 0.4, label="Δ图像级AUROC", color="#EF6C00")
    ax.barh(y + 0.2, [d["d_pix"] for d in rows], 0.4, label="Δ像素级AUROC", color="#2E7D32")
    ax.set_yticks(y); ax.set_yticklabels(names); ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("移除该词组后 AUROC 变化 (负=该词有正贡献)")
    ax.set_title("领域 Prompt 词条消融 (留一法, 零样本)"); ax.legend(); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout(); plt.savefig(R / "prompt_ablation_bar.png", dpi=150); print("prompt_ablation_bar.png")


def fig_domain_gain():
    data = json.loads((R / "winclip_domain_ablation.json").read_text(encoding="utf-8"))
    labels = ["通用prompt\n零样本", "领域prompt\n零样本", "领域prompt\n5样本"]
    img = [data[0]["img_AUROC_fused"], data[1]["img_AUROC_fused"], data[2]["img_AUROC_fused"]]
    pix = [data[0]["pix_AUROC_fused"], data[1]["pix_AUROC_fused"], data[2]["pix_AUROC_fused"]]
    x = np.arange(3); w = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    b1 = ax.bar(x - w/2, img, w, label="图像级AUROC(融合)", color="#1565C0")
    b2 = ax.bar(x + w/2, pix, w, label="像素级AUROC(融合)", color="#EF6C00")
    ax.bar_label(b1, fmt="%.3f", fontsize=9); ax.bar_label(b2, fmt="%.3f", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0.8, 1.0)
    ax.set_title("领域Prompt + 少样本的增益 (WinCLIP)"); ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(R / "domain_gain_bar.png", dpi=150); print("domain_gain_bar.png")


def fig_system_demo():
    from inspect_core import detect, overlay_heatmap, gen_report
    p = Path(r"E:\Code\XCY\assets\samples\defect_1.jpg")
    img = Image.open(p)
    res = detect(img)
    heat = overlay_heatmap(img, res["heatmap_norm"])
    report = gen_report(res)
    sz = res["input_size"]
    fig = plt.figure(figsize=(12, 4.8))
    ax1 = fig.add_subplot(1, 3, 1); ax1.imshow(img.resize((sz[1], sz[0]))); ax1.set_title("①上传芯块图像"); ax1.axis("off")
    ax2 = fig.add_subplot(1, 3, 2); ax2.imshow(heat); ax2.set_title("②异常热力图定位"); ax2.axis("off")
    ax3 = fig.add_subplot(1, 3, 3); ax3.axis("off")
    verdict = "缺陷 NG" if res["is_defect"] else "正常 OK"
    txt = (f"③大模型质检报告\n\n判定: {verdict}\n异常分数: {res['image_score']} (阈值{res['threshold']})\n"
           f"缺陷面积: {res['defect_area_ratio']}%\n定位框: {res['bbox']}\n\n" + report)
    ax3.text(0.0, 1.0, txt, va="top", ha="left", fontsize=9.5, wrap=True,
             bbox=dict(boxstyle="round", fc="#F7F7F9", ec="#bbb"))
    fig.suptitle("核燃料芯块智能质检系统 - 端到端输出 (Flask部署)", fontsize=14)
    plt.tight_layout(); plt.savefig(R / "system_demo.png", dpi=150); print("system_demo.png")


if __name__ == "__main__":
    fig_mvtec(); fig_prompt_ablation(); fig_domain_gain(); fig_system_demo()
    print("ALL DONE")
