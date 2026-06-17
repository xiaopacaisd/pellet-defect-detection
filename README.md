# 基于多模态大模型与迁移学习的核燃料芯块表面缺陷检测系统

> 《人工智能与大数据导论》课程设计 · 核燃料芯块表面缺陷检测

在核燃料芯块缺陷样本极度稀缺（仅 100 张带像素级标注）的约束下，系统对比 **迁移学习**（PatchCore / PaDiM）与 **多模态视觉语言大模型**（WinCLIP）两条技术路线，并提出 **核燃料芯块领域专用 Prompt** 与 **全局/局部异常分数拆分** 两项创新，最终构建「检测—定位—大模型质检报告—Web 部署」的端到端系统。

## ✨ 项目亮点

- **A+ 难度**：多模态大模型 + 迁移学习 + 少样本（zero/few-shot）异常检测与分割
- **创新点一**：面向芯块缺陷语义的领域专用 Prompt（crack/chip/scratch/pit/contamination），零样本像素级 AUROC 0.862 → **0.905**
- **创新点二**：全局/局部/融合异常分数显式拆分，分别优化「是否异常」与「异常在何处」
- **最优结果**：领域 Prompt + 5 样本 + 融合分数，图像级 AUROC **0.989** / 像素级 **0.967**，**超过全量训练的 PatchCore（0.975）**
- **大模型应用**：检测结果经 DeepSeek 生成结构化中文质检报告（无 API key 自动回退模板）
- **工程化**：Flask Web 服务 + Docker 容器化部署

## 📊 核心结果

| 模型（路线） | 训练样本 | 图像级 AUROC | 像素级 AUROC |
|---|---|---|---|
| PaDiM（迁移学习） | 200 正常 | 0.979 | 0.951 |
| PatchCore（迁移学习） | 200 正常 | 0.976 | 0.953 |
| WinCLIP（大模型，零样本） | 0 | 0.962 | 0.852 |
| **WinCLIP（领域Prompt+5样本）** | 5 正常 | **0.989** | **0.967** |

MVTec-AD 6 类泛化验证：零样本均值 0.844/0.807，5 样本 0.932/0.934（与原论文同量级）。

## 📁 目录结构

```
pellet-defect-detection/
├── README.md
├── requirements.txt
├── Dockerfile
├── src/                       # 源代码
│   ├── run_experiment.py      # 迁移学习基线 (PatchCore/PaDiM/WinCLIP) 对比
│   ├── winclip_domain.py      # 创新点: 领域Prompt + 全局/局部分数拆分消融
│   ├── winclip_heatmap.py     # 通用 vs 领域 Prompt 异常热力图对比
│   ├── mvtec_winclip.py       # MVTec-AD 公开基准泛化验证
│   ├── eval_curves.py         # ROC 曲线 + 混淆矩阵
│   ├── prompt_ablation.py     # Prompt 词条消融 (留一法)
│   ├── inspect_core.py        # 推理核心 + DeepSeek 质检报告生成
│   ├── app.py                 # Flask Web 部署
│   ├── make_roadmap.py        # 技术路线图
│   ├── make_paper_figs.py     # 论文配图生成
│   ├── build_paper.py         # 课程论文 docx 生成
│   └── build_dataset_doc.py   # 数据集说明文档生成
├── assets/
│   ├── refs/                  # 5 张正常参考图 (few-shot)
│   └── samples/               # 演示样本 (2正常 + 2缺陷)
├── results/                   # 全部指标 JSON + 9 张图
└── docs/
    ├── 课程设计论文.docx
    ├── 数据集说明文档.docx
    └── 演示视频脚本.md
```

## ⚙️ 环境

```bash
pip install -r requirements.txt
# 关键依赖: torch>=2.0, anomalib==1.1.0, open-clip-torch, flask, opencv-python, scikit-learn
```
开发环境：Python 3.10 + PyTorch 2.3 (CUDA) + anomalib 1.1.0，GPU RTX 4080 Super 16GB。

> ⚠️ **数据集路径**：`src/*.py` 中的数据集路径（`PELLET_ROOT` / `MVTEC` / `ROOT`）为开发机绝对路径，
> 复现时请改为本地数据集路径（目录结构见 `docs/数据集说明文档.docx`）。

> ⚠️ **中文 Windows 注意**：anomalib 的符号链接与 Rich 进度条在中文终端会报错，
> 脚本已内置补丁（无软链版本 + TQDM 进度条 + UTF-8）。

## 🚀 运行

```bash
# 1) 迁移学习与大模型四模型对比
python src/run_experiment.py --model patchcore
python src/run_experiment.py --model winclip --kshot 5

# 2) 创新点消融 (领域Prompt + 全局/局部分数)
python src/winclip_domain.py

# 3) 评估可视化 (ROC + 混淆矩阵) / Prompt 消融 / MVTec 泛化
python src/eval_curves.py
python src/prompt_ablation.py
python src/mvtec_winclip.py

# 4) 启动 Web 质检系统, 浏览器打开 http://127.0.0.1:5000
python src/app.py
```

## 🤖 大模型质检报告

`inspect_core.py` 将检测结果（异常分数、缺陷面积、外接框）构造 Prompt 调用 DeepSeek 生成报告。
启用方式：设置环境变量 `DEEPSEEK_API_KEY`；未设置时自动回退结构化模板，保证离线可演示。

## 🐳 Docker 部署

```bash
docker build -t pellet-qc .
docker run -p 5000:5000 -e DEEPSEEK_API_KEY=sk-xxx pellet-qc
```

## 📚 数据集

- 自有：核燃料芯块表面图像（正常 250 + 缺陷 100，含像素级掩码）
- 公开：MVTec-AD（CC BY-NC-SA 4.0，注明出处）

详见 `docs/数据集说明文档.docx`。
