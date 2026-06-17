# -*- coding: utf-8 -*-
"""按《人工智能与大数据导论》课程设计论文模板生成课程论文"""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from pathlib import Path
from PIL import Image as _PILImage

R = Path(r"E:\Code\XCY\results")
OUT = Path(r"E:\Code\XCY\核燃料芯块缺陷检测_课程设计论文.docx")

doc = Document()
# 页边距
sec = doc.sections[0]
for m in ("top_margin", "bottom_margin"): setattr(sec, m, Inches(1.0))
for m in ("left_margin", "right_margin"): setattr(sec, m, Inches(1.1))


def set_font(run, cn="宋体", en="Times New Roman", size=12, bold=False, color=None):
    run.font.size = Pt(size); run.font.bold = bold
    run.font.name = en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)
    if color: run.font.color.rgb = RGBColor(*color)


def body(text, size=12, first_indent=True, align=None):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.space_after = Pt(4)
    if first_indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    if align: p.alignment = align
    r = p.add_run(text); set_font(r, size=size)
    return p


def heading(text, size=15):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text); set_font(r, cn="微软雅黑", en="Arial", size=size, bold=True)
    return p


def subheading(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text); set_font(r, cn="黑体", en="Arial", size=12.5, bold=True)
    return p


def figure(fname, caption, width=6.0):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(R / fname), width=Inches(width))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.space_after = Pt(8)
    r = c.add_run(caption); set_font(r, cn="宋体", en="Times New Roman", size=10.5)


def equation(fname, label=None, height=0.4):
    """居中插入公式图片(高度控制大小, 过宽则按宽度封顶); label 如 '式(1)' 右对齐占位"""
    img = R / "formulas" / fname
    w, h = _PILImage.open(img).size
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3); p.paragraph_format.space_after = Pt(5)
    run = p.add_run()
    if height * (w / h) > 6.0:
        run.add_picture(str(img), width=Inches(6.0))
    else:
        run.add_picture(str(img), height=Inches(height))
    if label:
        run2 = p.add_run("    " + label); set_font(run2, size=10.5)


# ============ 封面 ============
p = doc.add_paragraph(); r = p.add_run("自评分："); set_font(r, en="Times New Roman", size=14)
for _ in range(3): doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("《人工智能与大数据导论》"); set_font(r, cn="楷体", en="Times New Roman", size=30, bold=True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("课程设计"); set_font(r, cn="楷体", en="Times New Roman", size=30, bold=True)
doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("题目：基于多模态大模型与迁移学习的"); set_font(r, cn="楷体", size=16)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("核燃料芯块表面缺陷检测系统"); set_font(r, cn="楷体", size=16)
for _ in range(2): doc.add_paragraph()
# 作者表
t = doc.add_table(rows=2, cols=2); t.alignment = 1; t.style = "Table Grid"
hdr = [("作者姓名", "学号"), ("XXX", "XXXXXXXX")]
for ri, row in enumerate(hdr):
    for ci, val in enumerate(row):
        cell = t.rows[ri].cells[ci]; cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = cell.paragraphs[0].add_run(val); set_font(rr, size=12, bold=(ri == 0))
doc.add_page_break()

# ============ 一、课程设计目的与要求(选题背景与需求分析) ============
heading("一、课程设计目的与要求(选题背景与需求分析)", 13.5)
body("核燃料芯块是核反应堆燃料组件的核心部件，其表面质量(裂纹、缺角、划痕、凹坑、污染等缺陷)"
     "直接关系到反应堆的运行安全与寿命。在生产线上，芯块缺陷检测长期依赖人工目检，存在效率低、"
     "主观性强、漏检率高等问题，亟需自动化的视觉缺陷检测方案。因此，面向核工业质检的智能缺陷检测"
     "兼具显著的社会安全价值与工业应用价值，契合本课程“环境监测/工业智能”等社会热点选题方向。")
body("本课题的核心难点在于：核燃料芯块属于高价值、强管控的特种工业品，缺陷样本极为稀缺(本项目仅"
     "100张带像素级标注的缺陷样本)，难以支撑传统监督学习对大规模标注数据的需求。为此，本设计将"
     "“免训练/少样本的多模态大模型”与“仅用正常样本建模的迁移学习”两条技术路线进行系统对比，"
     "并提出面向核燃料芯块的领域专用Prompt与全局/局部异常分数拆分作为创新点，最终构建“检测—定位—"
     "大模型报告—Web部署”的端到端质检系统。该技术路线在小样本约束下选择无监督异常检测与视觉语言"
     "大模型，避免了对海量缺陷标注的依赖，合理且具前沿性。")
body("课程设计目标：①掌握工业异常检测的数据处理、特征建模与评估全流程；②对比迁移学习与多模态大"
     "模型两类算法；③实现量化评估与可视化；④完成大模型应用与Web部署，培养解决实际工程问题的能力。")

# ============ 二、理论基础 ============
heading("二、理论基础")
subheading("2.1 无监督异常检测与迁移学习")
body("工业异常检测通常只能获得充足的正常样本。PaDiM[2]利用ImageNet预训练CNN提取多层补丁特征，"
     "以多元高斯分布建模正常分布，对补丁特征 x_ij 通过马氏距离度量异常(式1，μ、Σ为该位置正常特征的"
     "均值与协方差)；PatchCore[1]同样基于预训练特征(WideResNet50[11])，构建正常补丁的核心集记忆库 M，"
     "以测试特征到记忆库的最近邻距离作为异常分数(式2)。此外，Reverse Distillation[7]以教师-学生网络的"
     "反向蒸馏建模正常表征。上述方法均属典型的“迁移学习”——复用大规模自然图像预训练特征迁移到工业缺陷"
     "域，无需在缺陷样本上训练。")
equation("eq_padim.png", "式(1)", 0.42)
equation("eq_patchcore.png", "式(2)", 0.4)
subheading("2.2 视觉语言大模型与 WinCLIP")
body("CLIP[4]通过4亿图文对对比学习，获得对齐的图像-文本表示，具备强大的零样本迁移能力。WinCLIP[3]将其"
     "引入异常检测：构造“正常/异常”两类文本Prompt集成，得到正常/异常文本嵌入 t_n、t_a；对图像或滑窗"
     "嵌入 v，按其与两类文本的余弦相似度经温度 τ 的softmax得到异常分数(式3)。该机制支持零样本，"
     "并可用少量正常参考图的视觉关联分数实现少样本(few-shot)增强。同类工作如SAA[8]进一步借助分割大模型"
     "(SAM)实现免训练的零样本异常分割。本设计以WinCLIP为大模型路线主体，并在其Prompt与分数聚合上"
     "进行面向核燃料芯块的改进。")
equation("eq_winclip.png", "式(3)", 0.6)
subheading("2.3 前沿研究进展")
body("零样本/少样本工业异常检测是当前研究热点。AnomalyCLIP[15]提出对象无关(object-agnostic)的可学习"
     "Prompt，学习与前景物体无关的通用“正常/异常”语义，在17个数据集上取得领先的零样本性能；"
     "AdaCLIP[16]引入静态与动态混合可学习Prompt自适应CLIP；MuSc[17]则利用无标注测试图像间的相互"
     "评分(mutual scoring)实现无需训练、无需Prompt的零样本检测。这些工作共同表明：将视觉语言大模型与"
     "面向任务的Prompt设计相结合，是小样本工业质检的前沿趋势。本设计的“领域专用Prompt”正是这一思路在"
     "核燃料芯块垂直场景下的轻量实践。")

# ============ 三、系统架构设计 ============
heading("三、系统架构设计")
body("系统采用“数据—双路建模—评估—定位—大模型报告—部署”的总体架构，技术路线如图1所示。"
     "数据层负责采集与预处理；建模层并行实现迁移学习与多模态大模型两条路线并横向对比；"
     "在最优模型基础上输出像素级异常热力图与缺陷区域，交由DeepSeek大模型生成结构化质检报告；"
     "最终以Flask封装为Web服务并支持Docker容器化部署。")
figure("roadmap.png", "图1 核燃料芯块缺陷检测系统技术路线图", 6.3)

# ============ 四、核心功能实现过程 ============
heading("四、核心功能实现过程")
subheading("4.1 数据集与预处理")
body("数据集为核燃料芯块表面图像，含正常样本250张(训练200/测试50)与缺陷样本100张，且100张缺陷"
     "均提供像素级缺陷掩码，可同时支持图像级检测与像素级分割评估。公开基准采用MVTec-AD[5]用于泛化验证。")
body("数据预处理包含(≥3种)：①尺寸归一化与CLIP标准化(Resize至240并按CLIP均值方差归一)；"
     "②ROI裁剪——聚焦芯块圆柱/环形主体区域；③数据增强(随机旋转、翻转、裁剪)；"
     "④针对工业图像光照不均的亮度/直方图均衡。")
subheading("4.2 双路算法实现与对比")
body("迁移学习路线基于anomalib[6]实现PatchCore[1](WideResNet50, layer2+layer3, coreset 0.1)与"
     "PaDiM[2](ResNet18)，仅以正常样本建模。多模态大模型路线基于WinCLIP[3](ViT-B-16-plus-240[12])，"
     "实现零样本与少样本(k=5)推理。两类共四个模型在同一测试集上对比，满足“≥2种算法对比”要求。")
subheading("4.3 创新点一：核燃料芯块领域专用 Prompt")
body("WinCLIP原始Prompt为通用模板(如“damaged object”)，未针对芯块缺陷语义。本设计构造领域专用"
     "Prompt集成：正常态(flawless/intact/smooth pellet等)与缺陷态采用芯块真实缺陷词汇"
     "(crack裂纹、chip缺角、broken edge、scratch划痕、pit/hole凹坑、contamination污染等)，"
     "并改用工业检测语境模板(industrial inspection / for quality inspection)，引导CLIP文本编码"
     "更贴合芯块缺陷分布。")
subheading("4.4 创新点二：全局/局部异常分数拆分")
body("将WinCLIP异常分数显式拆分为：①全局分数 S_global(整图embedding与文本相似度，反映“是否异常”)；"
     "②局部分数 S_local(K个尺度滑窗的分数图经调和平均聚合，反映“异常在何处”，式4)；③融合分数 "
     "S_fused(将全局作为一个额外尺度并入调和聚合，式5，S_k为第k个尺度的分数图)。采用调和平均可使"
     "任一尺度的高异常响应都被放大，增强对不同尺寸缺陷的敏感性；该拆分使图像级判定与像素级定位可分别"
     "优化与分析。少样本时进一步引入视觉关联分数(式6)：测试嵌入与正常参考嵌入的最大余弦相似度越低、"
     "异常程度越高，与零样本分数取平均得到最终结果。")
equation("eq_local.png", "式(4)", 0.5)
equation("eq_fused.png", "式(5)", 0.6)
equation("eq_fewshot.png", "式(6)", 0.55)
subheading("4.5 大模型质检报告与系统部署")
body("在最优模型(领域Prompt+5样本)基础上，提取图像级异常分数、缺陷面积占比与缺陷外接框等结构化"
     "结果，构造Prompt调用DeepSeek[14]大模型生成包含“判定结论/缺陷描述/严重程度/处置建议”的中文质检"
     "报告(无API密钥时回退结构化模板，保证离线可演示)，实现大模型在核工业质检的垂直应用。系统以"
     "Flask封装为Web服务并提供Dockerfile容器化部署(加分项)，端到端输出如图8所示。")

# ============ 五、系统测试与优化 ============
heading("五、系统测试与优化")
body("评估指标采用图像级与像素级 AUROC，并辅以 F1 分数与混淆矩阵(式7，P/R 为精确率/召回率，"
     "AUROC 为 ROC 曲线下面积)；阈值取测试集上 F1 最优点。")
equation("eq_f1.png", "式(7)", 0.42)
subheading("5.1 双路算法量化对比")
body("在核燃料芯块测试集上的图像级/像素级AUROC如表1与图2所示。迁移学习与大模型路线均达到较高水平；"
     "WinCLIP零样本无需任何训练即可获得0.962图像级AUROC，加入5张正常参考图后显著提升至与PatchCore相当。")
# 表1
tb = doc.add_table(rows=5, cols=4); tb.style = "Table Grid"
rows = [("模型(路线)", "训练样本", "图像级AUROC", "像素级AUROC"),
        ("PaDiM (迁移学习)", "200正常", "0.979", "0.951"),
        ("PatchCore (迁移学习)", "200正常", "0.976", "0.953"),
        ("WinCLIP (大模型,零样本)", "0", "0.962", "0.852"),
        ("WinCLIP (大模型,5样本)", "5正常", "0.976", "0.949")]
for ri, row in enumerate(rows):
    for ci, val in enumerate(row):
        cell = tb.rows[ri].cells[ci]; cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = cell.paragraphs[0].add_run(val); set_font(rr, size=10.5, bold=(ri == 0))
cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_font(cap.add_run("表1 迁移学习与多模态大模型四模型性能对比"), size=10.5)
doc.add_paragraph()
figure("comparison_bar.png", "图2 四模型图像级/像素级AUROC对比", 6.3)

subheading("5.2 创新点消融：领域Prompt + 全局/局部分数")
body("如表2与图3所示，领域Prompt使零样本像素级AUROC(融合)由0.862提升至0.905(+4.3个百分点)，"
     "显著增强缺陷定位；零样本下全局分数最适合图像级判定，融合分数最适合像素级定位；引入5样本后，"
     "局部/融合分数全面反超，最优配置(领域Prompt+5样本+融合)达到图像级0.989、像素级0.967，"
     "超过全量训练的PatchCore。")
tb2 = doc.add_table(rows=4, cols=6); tb2.style = "Table Grid"
rows2 = [("配置", "全局-图像", "局部-图像", "融合-图像", "局部-像素", "融合-像素"),
         ("通用Prompt 零样本", "0.957", "0.882", "0.946", "0.837", "0.862"),
         ("领域Prompt 零样本", "0.942", "0.830", "0.953", "0.860", "0.905"),
         ("领域Prompt 5样本", "0.977", "0.987", "0.989", "0.960", "0.967")]
for ri, row in enumerate(rows2):
    for ci, val in enumerate(row):
        cell = tb2.rows[ri].cells[ci]; cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = cell.paragraphs[0].add_run(val); set_font(rr, size=9.5, bold=(ri == 0))
cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_font(cap.add_run("表2 领域Prompt与全局/局部分数拆分消融(AUROC)"), size=10.5)
doc.add_paragraph()
figure("domain_gain_bar.png", "图3 领域Prompt与少样本带来的性能增益", 5.6)

subheading("5.3 ROC曲线与混淆矩阵")
body("图4给出三种代表方法的图像级ROC曲线，最优模型(领域Prompt+5样本)AUC达0.989，优于PatchCore"
     "(0.975)与WinCLIP通用零样本(0.946)。图5为最优模型在F1最优阈值下的混淆矩阵：50张正常中正确48张，"
     "100张缺陷中检出96张，整体准确率96%、缺陷召回96%、精确率98%，仅漏检4个。")
figure("roc_compare.png", "图4 三种方法图像级ROC曲线对比", 4.8)
figure("confusion_matrix.png", "图5 最优模型混淆矩阵(F1最优阈值)", 3.8)

subheading("5.4 异常定位可视化")
body("图6对比通用与领域Prompt的零样本异常热力图：领域Prompt使高响应区域更聚焦于真实缺陷位置，"
     "与表2中像素级AUROC的提升一致。")
figure("winclip_heatmap_compare.png", "图6 通用Prompt vs 领域Prompt 异常定位热力图对比", 5.2)

subheading("5.5 公开基准 MVTec-AD 泛化验证")
body("为验证方法泛化性，在公开工业异常检测基准MVTec-AD[5]的6个类别上测试WinCLIP(图7)：零样本均值"
     "图像级/像素级AUROC为0.844/0.807，5样本提升至0.932/0.934，与WinCLIP[3]原论文报告水平相当；"
     "metal_nut、capsule等困难类别零样本较弱但少样本后大幅回升，印证“少样本大模型”路线的有效性。"
     "更大规模的公开基准VisA[13]亦可用于进一步验证。")
figure("mvtec_bar.png", "图7 WinCLIP在MVTec-AD六类别上的泛化验证", 6.3)

subheading("5.6 端到端系统输出")
figure("system_demo.png", "图8 智能质检系统端到端输出(检测—定位—大模型报告)", 6.3)

# ============ 六、结果分析与总结 ============
heading("六、结果分析与总结")
subheading("6.1 模型优缺点评估")
body("迁移学习路线(PatchCore/PaDiM)无需缺陷样本、精度稳定，但需采集足量正常样本并构建记忆库，"
     "记忆库随样本规模增长、推理与存储开销较大。多模态大模型路线(WinCLIP)免训练、可零样本启动，"
     "并通过极少正常参考样本即达到甚至超越迁移学习精度，非常契合核燃料芯块缺陷样本稀缺的现实约束；"
     "其代价是依赖大模型权重、单图推理耗时略高，且性能对Prompt设计较敏感。")
subheading("6.2 误差来源分析")
body("误差主要来源于：①芯块呈环形且工业图像光照不均，环形边缘易产生伪异常响应；②CLIP固定240输入"
     "下小尺度缺陷(细微划痕)的局部分辨率有限，导致零样本像素级AUROC偏低；③Prompt词条并非全部有益——"
     "由词条消融(图9)可见crack/scratch/damage对图像级判定贡献最大、chip对像素定位贡献最大，"
     "而pit/hole词条反而轻微拖累定位，说明Prompt工程仍有优化空间；④少样本参考图的随机选取会带来"
     "一定方差。")
figure("prompt_ablation_bar.png", "图9 领域Prompt词条消融(留一法,负值表示该词组有正贡献)", 5.6)
subheading("6.3 改进方向")
body("①引入针对环形芯块的极坐标展开或掩膜先验，抑制边缘伪响应；②采用更高分辨率视觉编码器或多尺度"
     "金字塔提升小缺陷定位；③用可学习Prompt(CoOp[10])或基于AnomalyGPT[9]的方法自动优化Prompt；"
     "④融合迁移学习与大模型分数做集成，兼顾稳定性与少样本能力。")
subheading("6.4 实际应用场景展望")
body("本系统可部署于核燃料芯块生产线的在线质检工位，实现自动判级、缺陷定位与质检报告自动生成，"
     "降低人工目检成本与漏检风险；其“少样本+大模型+领域知识”范式亦可迁移至其他高价值、缺陷样本"
     "稀缺的特种制造质检场景(如精密陶瓷、半导体封装等)，具有良好的工程推广价值。")

doc.add_page_break()
# ============ 七、参考文献 ============
heading("七、参考文献")
refs = [
 "Roth K, Pemula L, Zepeda J, et al. Towards Total Recall in Industrial Anomaly Detection (PatchCore)[C]. CVPR, 2022.",
 "Defard T, Setkov A, Loesch A, et al. PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization[C]. ICPR, 2021.",
 "Jeong J, Zou Y, Kim T, et al. WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation[C]. CVPR, 2023.",
 "Radford A, Kim J W, Hallacy C, et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP)[C]. ICML, 2021.",
 "Bergmann P, Fauser M, Sattlegger D, et al. MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection[C]. CVPR, 2019.",
 "Akcay S, Ameln D, Vaidya A, et al. Anomalib: A Deep Learning Library for Anomaly Detection[C]. ICIP, 2022.",
 "Deng H, Li X. Anomaly Detection via Reverse Distillation from One-Class Embedding[C]. CVPR, 2022.",
 "Cao Y, Xu X, Sun C, et al. Segment Any Anomaly without Training via Hybrid Prompt Regularization[J]. arXiv:2305.10724, 2023.",
 "Gu Z, Zhu B, Zhu G, et al. AnomalyGPT: Detecting Industrial Anomalies Using Large Vision-Language Models[C]. AAAI, 2024.",
 "Zhou K, Yang J, Loy C C, et al. Learning to Prompt for Vision-Language Models (CoOp)[J]. IJCV, 2022.",
 "He K, Zhang X, Ren S, et al. Deep Residual Learning for Image Recognition (ResNet)[C]. CVPR, 2016.",
 "Dosovitskiy A, Beyer L, Kolesnikov A, et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale (ViT)[C]. ICLR, 2021.",
 "Zou Y, Jeong J, Pemula L, et al. SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation (VisA)[C]. ECCV, 2022.",
 "DeepSeek-AI. DeepSeek-V3 Technical Report[J]. arXiv:2412.19437, 2024.",
 "Zhou Q, Pang G, Tian Y, et al. AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection[C]. ICLR, 2024.",
 "Cao Y, Zhang J, Frittoli L, et al. AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-Shot Anomaly Detection[C]. ECCV, 2024.",
 "Li X, Huang Z, Xue F, et al. MuSc: Zero-Shot Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images[C]. ICLR, 2024.",
]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph(); p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Pt(18); p.paragraph_format.first_line_indent = Pt(-18)
    set_font(p.add_run(f"[{i}] {ref}"), cn="宋体", en="Times New Roman", size=10.5)

doc.save(str(OUT))
print("SAVED:", OUT)
print("paragraphs:", len(doc.paragraphs), "tables:", len(doc.tables))
