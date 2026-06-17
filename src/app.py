"""
核燃料芯块智能质检系统 - Flask Web 部署
上传芯块图像 -> WinCLIP(领域prompt+少样本)检测 -> 热力图定位 + 大模型质检报告
运行: python app.py   然后浏览器打开 http://127.0.0.1:5000
"""
from flask import Flask, request, render_template_string
from PIL import Image

from inspect_core import detect, overlay_heatmap, pil_to_b64, gen_report, IMG_THR

app = Flask(__name__)

PAGE = """
<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>核燃料芯块智能质检系统</title>
<style>
 body{font-family:"Microsoft YaHei",sans-serif;max-width:960px;margin:24px auto;color:#222;padding:0 16px}
 h1{font-size:22px} .sub{color:#666;font-size:13px;margin-bottom:18px}
 .card{border:1px solid #e2e2e2;border-radius:10px;padding:18px;margin:14px 0;box-shadow:0 1px 4px #0001}
 .badge{display:inline-block;padding:4px 14px;border-radius:14px;color:#fff;font-weight:bold}
 .ng{background:#e53935} .ok{background:#2e7d32}
 .imgs{display:flex;gap:16px;flex-wrap:wrap} .imgs figure{margin:0} .imgs img{width:300px;border-radius:8px}
 .imgs figcaption{text-align:center;color:#666;font-size:13px;margin-top:6px}
 .metrics{display:flex;gap:24px;margin:12px 0;font-size:14px} .metrics b{font-size:18px;display:block}
 pre{background:#f7f7f9;padding:14px;border-radius:8px;white-space:pre-wrap;line-height:1.7}
 input[type=submit]{background:#1565c0;color:#fff;border:0;padding:9px 22px;border-radius:6px;cursor:pointer}
</style></head><body>
<h1>🔬 核燃料芯块智能质检系统</h1>
<div class="sub">WinCLIP 多模态大模型(领域Prompt + 少样本) · 异常定位 + DeepSeek 自动质检报告</div>
<div class="card">
 <form method="post" action="/predict" enctype="multipart/form-data">
   <input type="file" name="image" accept="image/*" required>
   <input type="submit" value="开始检测">
 </form>
</div>
{% if res %}
<div class="card">
  <span class="badge {{'ng' if res.is_defect else 'ok'}}">
    {{ '缺陷 NG' if res.is_defect else '正常 OK' }}</span>
  <div class="metrics">
    <div>异常分数<b>{{res.image_score}}</b>阈值 {{res.threshold}}</div>
    <div>缺陷面积占比<b>{{res.defect_area_ratio}}%</b></div>
    <div>定位框(x,y,w,h)<b>{{res.bbox or '—'}}</b></div>
  </div>
  <div class="imgs">
    <figure><img src="data:image/png;base64,{{orig}}"><figcaption>原图</figcaption></figure>
    <figure><img src="data:image/png;base64,{{heat}}"><figcaption>异常热力图(JET越红越异常)</figcaption></figure>
  </div>
</div>
<div class="card"><h3>🤖 大模型质检报告</h3><pre>{{report}}</pre></div>
{% endif %}
</body></html>
"""


@app.route("/")
def index():
    return render_template_string(PAGE, res=None)


@app.route("/predict", methods=["POST"])
def predict():
    f = request.files["image"]
    img = Image.open(f.stream).convert("RGB")
    res = detect(img)
    heat = overlay_heatmap(img, res["heatmap_norm"])
    report = gen_report(res)
    res_view = {k: v for k, v in res.items() if k != "heatmap_norm"}
    return render_template_string(
        PAGE, res=res_view, report=report,
        orig=pil_to_b64(img.resize((res["input_size"][1], res["input_size"][0]))),
        heat=pil_to_b64(heat),
    )


if __name__ == "__main__":
    print(f"[启动] 图像级判定阈值={IMG_THR}; 打开 http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
