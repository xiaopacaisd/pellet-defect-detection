# 核燃料芯块智能质检系统 - 部署镜像
FROM python:3.10-slim

# OpenCV 运行所需系统库
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 代码与资源
COPY src/ ./src/
COPY assets/ ./assets/

# 可选: 设置大模型 API key 以启用 DeepSeek 报告(不设则用结构化模板)
# ENV DEEPSEEK_API_KEY=sk-xxx
# 提示: 容器首次启动会自动下载 CLIP(ViT-B-16-plus-240, ~834MB)权重;
#       离线部署可预先挂载宿主机 ~/.cache/clip 到 /root/.cache/clip

EXPOSE 5000
CMD ["python", "src/app.py"]
