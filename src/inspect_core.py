"""
核燃料芯块质检 - 推理核心 + 大模型质检报告生成
================================================
- detect():   WinCLIP(领域prompt + 5样本) 推理, 返回异常分数/热力图/缺陷区域
- gen_report(): 调用 DeepSeek 大模型生成结构化质检报告(多模态垂直应用);
               无 API key 时回退到结构化模板, 保证离线可演示。
被 Flask app.py 复用。
"""
import os
import io
import base64
from pathlib import Path

import numpy as np
import torch
import cv2
from PIL import Image

import anomalib.models.image.winclip.torch_model as wt
from anomalib.models.image.winclip.torch_model import WinClipModel
from winclip_domain import domain_prompt_ensemble, score_batch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HERE = Path(__file__).parent
# 兼容扁平布局(assets与本文件同级)与包布局(src/ 下, assets在上一级)
REF_DIR = HERE / "assets" / "refs"
if not REF_DIR.exists():
    REF_DIR = HERE.parent / "assets" / "refs"
CLASS_NAME = "nuclear fuel pellet"
IMG_THR = 0.263          # eval_curves 得到的 F1 最优图像级阈值(像素判定同此绝对阈值)

_MODEL = None


def get_model():
    """惰性加载 WinCLIP(领域prompt) + 5张正常参考图(few-shot)。"""
    global _MODEL
    if _MODEL is None:
        wt.create_prompt_ensemble = domain_prompt_ensemble
        model = WinClipModel(class_name=CLASS_NAME, scales=(2, 3), apply_transform=False).to(DEVICE).eval()
        refs = sorted(REF_DIR.glob("*"))
        ref = torch.stack([model._transform(Image.open(p).convert("RGB")) for p in refs]).to(DEVICE)
        model.setup(reference_images=ref)
        _MODEL = model
    return _MODEL


@torch.no_grad()
def detect(pil_img: Image.Image) -> dict:
    """对单张芯块图做缺陷检测, 返回分数/判定/热力图/缺陷区域信息。"""
    model = get_model()
    batch = model._transform(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)
    _, _, fused = score_batch(model, batch)
    size = batch.shape[-2:]
    amap = torch.nn.functional.interpolate(fused.unsqueeze(1), size=size, mode="bilinear").squeeze().cpu().numpy()

    image_score = float(fused.amax().cpu())
    is_defect = image_score >= IMG_THR

    # 缺陷像素用与图像级一致的绝对阈值判定(正常图整图<阈值->面积0)
    mask = (amap >= IMG_THR).astype(np.uint8)
    defect_ratio = float(mask.mean())
    # 归一化图仅用于热力可视化叠加
    norm = (amap - amap.min()) / (amap.max() - amap.min() + 1e-8)

    bbox = None
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        c = max(cnts, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        bbox = [int(x), int(y), int(w), int(h)]

    return {
        "image_score": round(image_score, 4),
        "threshold": IMG_THR,
        "is_defect": bool(is_defect),
        "defect_area_ratio": round(defect_ratio * 100, 2),  # %
        "bbox": bbox,
        "heatmap_norm": norm,   # HxW float [0,1]
        "input_size": [int(size[0]), int(size[1])],
    }


def overlay_heatmap(pil_img: Image.Image, norm_map: np.ndarray) -> Image.Image:
    """把热力图叠加到原图, 返回PIL。"""
    h, w = norm_map.shape
    base = np.array(pil_img.convert("RGB").resize((w, h)))
    heat = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    blended = (0.55 * base + 0.45 * heat).astype(np.uint8)
    return Image.fromarray(blended)


def pil_to_b64(pil_img: Image.Image) -> str:
    buf = io.BytesIO(); pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------- 大模型质检报告 ----------------
SYSTEM_PROMPT = (
    "你是核燃料芯块表面质检的资深质量工程师。根据视觉异常检测模型给出的量化结果, "
    "撰写一份专业、简洁的中文质检报告, 包含四部分: 1)判定结论 2)缺陷描述 3)严重程度评级 "
    "4)处置建议。语言专业克制, 不超过250字。"
)


def _build_user_prompt(res: dict) -> str:
    loc = f"主要缺陷区域外接框(x,y,w,h)={res['bbox']}" if res["bbox"] else "未定位到明显集中缺陷区域"
    return (
        f"检测模型: WinCLIP(领域prompt+少样本); "
        f"图像级异常分数={res['image_score']}(阈值{res['threshold']}); "
        f"模型判定={'缺陷NG' if res['is_defect'] else '正常OK'}; "
        f"高异常区域面积占比={res['defect_area_ratio']}%; {loc}。"
        f"请据此生成质检报告。"
    )


def _call_deepseek(user_prompt: str):
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        return None
    import requests
    try:
        r = requests.post(
            "https://api.deepseek.com/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={"model": "deepseek-chat",
                  "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": user_prompt}],
                  "temperature": 0.3},
            timeout=60,
        )
        return r.json()["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"[大模型调用失败, 回退模板] {e}\n\n" + _template_report_from_prompt(user_prompt)


def _severity(res: dict) -> str:
    if not res["is_defect"]:
        return "合格(无需处置)"
    r = res["defect_area_ratio"]
    margin = res["image_score"] - res["threshold"]
    if r > 8 or margin > 0.25:
        return "严重(Ⅲ级)"
    if r > 3 or margin > 0.1:
        return "中等(Ⅱ级)"
    return "轻微(Ⅰ级)"


def _template_report(res: dict) -> str:
    """无大模型时的结构化模板报告(确保离线可演示)。"""
    verdict = "缺陷 (NG)" if res["is_defect"] else "正常 (OK)"
    sev = _severity(res)
    loc = (f"高异常响应集中于外接框 {res['bbox']} 区域" if res["bbox"]
           else "未检出集中异常区域")
    if res["is_defect"]:
        advice = ("建议隔离该芯块并转入复检流程; 依据缺陷位置核查研磨/烧结工序参数, "
                  "排查是否存在裂纹、缺角或表面污染。")
    else:
        advice = "可放行进入下一道工序, 建议保留检测记录以备追溯。"
    return (
        f"一、判定结论: {verdict} (图像级异常分数 {res['image_score']}, 判定阈值 {res['threshold']})\n"
        f"二、缺陷描述: {loc}; 高异常区域面积占比约 {res['defect_area_ratio']}%。\n"
        f"三、严重程度: {sev}\n"
        f"四、处置建议: {advice}"
    )


def _template_report_from_prompt(_):
    return "（模板报告需结构化结果, 请使用 gen_report(res)）"


def gen_report(res: dict) -> str:
    """优先用 DeepSeek 大模型; 无 key 时回退结构化模板。"""
    out = _call_deepseek(_build_user_prompt(res))
    if out:
        return out
    return _template_report(res)


if __name__ == "__main__":
    # 自测: 跑 assets/samples 下的样本
    for p in sorted((HERE / "assets" / "samples").glob("*")):
        img = Image.open(p)
        res = detect(img)
        print(f"\n===== {p.name} =====")
        print({k: v for k, v in res.items() if k != "heatmap_norm"})
        print(gen_report(res))
