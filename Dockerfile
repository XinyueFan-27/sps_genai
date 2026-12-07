# 基于 Module 3 Activity 的 Dockerfile
# [改动] python:3.12 → 3.13（pyproject.toml 要求 >=3.13）
FROM python:3.13-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates
ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN sh /uv-installer.sh && rm /uv-installer.sh
ENV PATH="/root/.local/bin/:$PATH"
WORKDIR /code
COPY pyproject.toml uv.lock /code/
RUN uv sync --frozen
COPY ./app /code/app
# [改动] 把训练好的模型权重（CNN/GAN/diffusion/EBM + 微调的 GPT-2）一起复制进镜像
COPY ./models /code/models
CMD ["uv", "run", "fastapi", "run", "app/main.py", "--port", "80"]
