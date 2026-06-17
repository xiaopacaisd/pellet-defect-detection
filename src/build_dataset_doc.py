# -*- coding: utf-8 -*-
"""生成数据集说明文档(来源/规模/字段说明)"""
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from pathlib import Path

OUT = Path(__file__).parent.parent / "docs" / "数据集说明文档.docx"
doc = Document()


def set_font(run, cn="宋体", en="Times New Roman", size=12, bold=False):
    run.font.size = Pt(size); run.font.bold = bold; run.font.name = en
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cn)


def title(text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run(text), cn="黑体", en="Arial", size=18, bold=True)


def heading(text):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(4)
    set_font(p.add_run(text), cn="微软雅黑", en="Arial", size=13.5, bold=True)


def body(text, indent=True):
    p = doc.add_paragraph(); p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.space_after = Pt(3)
    if indent: p.paragraph_format.first_line_indent = Pt(24)
    set_font(p.add_run(text), size=12)


def table(rows, widths=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.style = "Table Grid"
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = t.rows[ri].cells[ci]; cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT
            set_font(cell.paragraphs[0].add_run(val), size=10.5, bold=(ri == 0))
    doc.add_paragraph()


title("数据集说明文档")
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_font(p.add_run("核燃料芯块表面缺陷检测 课程设计"), cn="楷体", size=12)
doc.add_paragraph()

heading("一、数据集概览")
body("本项目使用两个数据集：①自有核燃料芯块表面图像数据集(主数据集，用于实际任务)；"
     "②公开工业异常检测基准 MVTec-AD(用于方法泛化性验证)。两者均采用 MVTec 标准目录结构组织。")

heading("二、自有数据集：核燃料芯块表面图像")
table([
    ("项目", "说明"),
    ("名称", "pellet3_gt100_enhance"),
    ("来源", "核燃料芯块产线/实验室采集的表面工业图像，经图像增强(enhance)预处理"),
    ("任务", "无监督异常检测 + 像素级缺陷分割"),
    ("总规模", "350 张：正常 250 张 + 缺陷 100 张"),
    ("训练集", "train/good：正常样本 200 张(仅正常，用于建模)"),
    ("测试集", "test/good 50 张 + test/defect 100 张"),
    ("标注", "100 张缺陷均提供像素级二值掩码(ground_truth/defect)"),
    ("缺陷类型", "裂纹(crack)、缺角(chip)、划痕(scratch)、凹坑/孔洞(pit/hole)、污染(contamination)等"),
    ("图像格式", "JPG 工业图像；芯块呈环形结构"),
    ("掩码格式", "PNG 二值图，白色(255)=缺陷区域，黑色(0)=正常区域"),
])

heading("三、自有数据集目录结构与命名规则")
body("采用 MVTec 标准格式，目录与文件命名如下：", indent=False)
for line in [
    "pellet3_gt100_enhance/",
    "├── train/good/            # 正常训练图 200 张 (good_xxxx.jpg)",
    "├── test/good/             # 正常测试图 50 张",
    "├── test/defect/           # 缺陷测试图 100 张 (defect_0001.jpg ...)",
    "└── ground_truth/defect/   # 对应像素掩码 (defect_0001_mask.png ...)",
]:
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0)
    set_font(p.add_run(line), cn="宋体", en="Consolas", size=10.5)
doc.add_paragraph()
body("字段对应关系：缺陷图 test/defect/defect_XXXX.jpg 与其掩码 "
     "ground_truth/defect/defect_XXXX_mask.png 按编号一一对应(同序匹配)。")

heading("四、公开数据集：MVTec-AD")
table([
    ("项目", "说明"),
    ("来源", "MVTec Software GmbH；Bergmann 等, CVPR 2019"),
    ("地址", "https://www.mvtec.com/company/research/datasets/mvtec-ad"),
    ("规模", "15 个类别，共 5000+ 张高分辨率图像(本项目选用 6 类做泛化验证：\n"
            "bottle, hazelnut, capsule, grid, wood, metal_nut)"),
    ("结构", "同上 MVTec 格式：train/good、test/<缺陷类型>、ground_truth/<缺陷类型>"),
    ("掩码命名", "<编号>_mask.png，与对应缺陷图按编号匹配"),
    ("许可", "学术非商业用途(CC BY-NC-SA 4.0)，使用须注明出处"),
])

heading("五、数据预处理")
body("①尺寸归一化与 CLIP 标准化(Resize 至 240×240 并按 CLIP 均值/方差归一)；"
     "②ROI 裁剪，聚焦芯块主体区域；③数据增强(随机旋转、翻转、裁剪)；"
     "④针对工业图像光照不均的亮度/直方图均衡。掩码统一最近邻缩放并二值化。")

heading("六、使用说明")
body("迁移学习(PatchCore/PaDiM)与大模型(WinCLIP)路线均仅使用 train/good 中的正常样本进行建模/参考，"
     "缺陷样本仅用于测试评估，符合工业异常检测“仅正常样本可得”的现实设定。评估指标采用图像级与"
     "像素级 AUROC、F1、ROC 曲线与混淆矩阵。")

doc.save(str(OUT))
print("SAVED:", OUT)
