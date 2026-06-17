# -*- coding: utf-8 -*-
"""把论文用到的数学公式渲染为PNG(matplotlib mathtext), 供docx嵌入"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(r"E:\Code\XCY\results\formulas")
OUT.mkdir(parents=True, exist_ok=True)

FORMULAS = {
    "eq_padim":     r"$M(x_{ij})=\sqrt{(x_{ij}-\mu_{ij})^{\top}\,\Sigma_{ij}^{-1}\,(x_{ij}-\mu_{ij})}$",
    "eq_patchcore": r"$s=\min_{m\in\mathcal{M}}\;\| f(x)-m \|_{2}$",
    "eq_winclip":   r"$s=\frac{\exp(\langle v,t_a\rangle/\tau)}{\exp(\langle v,t_n\rangle/\tau)+\exp(\langle v,t_a\rangle/\tau)}$",
    "eq_local":     r"$S_{\mathrm{local}}=\frac{K}{\sum_{k=1}^{K}1/S_k}$",
    "eq_fused":     r"$S_{\mathrm{fused}}=\frac{K+1}{\,1/S_{\mathrm{global}}+\sum_{k=1}^{K}1/S_k\,}$",
    "eq_fewshot":   r"$s_{\mathrm{ref}}(v_i)=\frac{1}{2}\left(1-\max_{r\in R}\frac{\langle v_i,r\rangle}{\| v_i \|\,\| r \|}\right)$",
    "eq_f1":        r"$\mathrm{F1}=\frac{2\,P\,R}{P+R},\quad \mathrm{AUROC}=\int_{0}^{1}\mathrm{TPR}\,d(\mathrm{FPR})$",
}

for name, tex in FORMULAS.items():
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, tex, fontsize=20)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.05,
                transparent=False, facecolor="white")
    plt.close(fig)
    print("saved", name)
print("ALL DONE ->", OUT)
