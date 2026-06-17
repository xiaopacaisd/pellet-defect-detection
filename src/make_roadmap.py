"""生成技术路线图 (报告要求: 含技术路线图)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(12, 5.5))
ax.set_xlim(0, 12); ax.set_ylim(0, 9); ax.axis("off")

def box(x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                 fc=color, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=16, lw=1.6, color="#555"))

C1, C2, C3, C4, C5 = "#E3F2FD", "#FFF3E0", "#E8F5E9", "#F3E5F5", "#FFEBEE"

# 主流程(上排)
box(0.3, 6.4, 2.2, 1.5, "1. 数据采集\n核燃料芯块\n100缺陷+250正常\n(像素级mask)", C1)
box(3.0, 6.4, 2.2, 1.5, "2. 数据预处理\nCLIP归一化/ROI裁剪\n数据增强/直方图均衡\n(≥3种)", C2)
box(5.7, 6.4, 2.6, 1.5, "3. 双路建模对比\n迁移学习: PatchCore/PaDiM\n大模型: WinCLIP\n(领域Prompt+少样本)", C3)
box(9.0, 6.4, 2.6, 1.5, "4. 创新点\n领域Prompt + 全局/局部\n异常分数拆分\n+ 词条消融", C3)
arrow(2.5, 7.15, 3.0, 7.15)
arrow(5.2, 7.15, 5.7, 7.15)
arrow(8.3, 7.15, 9.0, 7.15)

# 下排
box(9.0, 3.6, 2.6, 1.5, "5. 量化评估\nImage/Pixel-AUROC\nROC/混淆矩阵\nMVTec泛化验证", C4)
box(5.7, 3.6, 2.6, 1.5, "6. 异常定位\n多尺度热力图\n缺陷区域分割", C4)
box(3.0, 3.6, 2.2, 1.5, "7. 大模型报告\nDeepSeek生成\n结构化质检报告", C5)
box(0.3, 3.6, 2.2, 1.5, "8. 部署\nFlask Web服务\nDocker容器化", C5)
arrow(10.3, 6.4, 10.3, 5.1)       # 4->5
arrow(9.0, 4.35, 8.3, 4.35)       # 5->6
arrow(5.7, 4.35, 5.2, 4.35)       # 6->7
arrow(3.0, 4.35, 2.5, 4.35)       # 7->8

# 结论条
box(0.3, 1.0, 11.3, 1.3,
    "核心结论: 领域Prompt+5样本WinCLIP(Image-AUROC 0.989 / Pixel-AUROC 0.967) 超越全量训练的PatchCore(0.975) —— "
    "免训练大模型+领域知识, 极少样本即可满足核工业稀缺缺陷样本场景", "#FFFDE7")

ax.text(6, 8.5, "核燃料芯块缺陷检测 —— 技术路线图", ha="center", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig(r"E:\Code\XCY\results\roadmap.png", dpi=150, bbox_inches="tight")
print("[saved] results/roadmap.png")
